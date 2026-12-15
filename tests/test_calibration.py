import json

import numpy as np
import pytest
from helpers import CASES, ground_error, true_camera, visible_keypoints

from topotrack.calibration import (
    LineObs,
    calibrate,
    load_calibration,
    points_from_mapping,
)
from topotrack.pitch import Pitch


@pytest.mark.parametrize("model", sorted(CASES))
def test_point_calibration_recovers_camera(model):
    cam = true_camera(model)
    obs = visible_keypoints(cam, noise=0.5, seed=1)
    assert len(obs) >= 10
    checks, used = obs[::4], [o for i, o in enumerate(obs) if i % 4]
    res = calibrate(model, cam.image_size, used, check_points=checks)
    assert res.rms_px < 1.5
    assert res.check_rmse_px < 2.0
    assert res.check_rmse_m < 0.5
    assert ground_error(cam, res.camera) < 0.6
    assert res.covariance.shape == (len(res.free_params),) * 2
    assert all(np.isfinite(v) and v >= 0 for v in res.param_std().values())


def test_noise_free_points_are_exact():
    cam = true_camera("pinhole")
    obs = visible_keypoints(cam)
    res = calibrate("pinhole", cam.image_size, obs, distortion="radial2")
    assert res.rms_px < 1e-4
    assert ground_error(cam, res.camera) < 1e-3


def test_too_few_points():
    cam = true_camera("pinhole")
    with pytest.raises(ValueError):
        calibrate("pinhole", cam.image_size, visible_keypoints(cam)[:3])


def test_lines_improve_distortion():
    cam = true_camera("pinhole")
    pitch = Pitch()
    obs = visible_keypoints(cam, noise=0.5, seed=2)[:6]
    rng = np.random.default_rng(3)
    lines = []
    for name, el in pitch.elements.items():
        pts = el.sample(0.5)
        uv, ok = cam.project(pts)
        inside = ok & (uv[:, 0] >= 0) & (uv[:, 0] < 1920) & (uv[:, 1] >= 0) & (uv[:, 1] < 1080)
        if inside.sum() > 10:
            lines.append(LineObs(name, uv[inside] + rng.normal(0, 0.7, (inside.sum(), 2))))
    points_only = calibrate("pinhole", cam.image_size, obs)
    with_lines = calibrate("pinhole", cam.image_size, obs, lines=lines)
    assert with_lines.n_line_pixels > 500
    assert ground_error(cam, with_lines.camera) < ground_error(cam, points_only.camera)
    assert ground_error(cam, with_lines.camera) < 0.15


def test_save_and_load(tmp_path):
    cam = true_camera("fisheye")
    res = calibrate("fisheye", cam.image_size, visible_keypoints(cam, noise=0.3))
    path = tmp_path / "calibration.json"
    res.save(path)
    loaded, pitch, raw = load_calibration(path)
    np.testing.assert_allclose(loaded.get_params(), res.camera.get_params())
    assert pitch == Pitch()
    assert raw["quality"]["n_points"] == res.n_points
    json.loads(path.read_text())  # valid JSON


def test_points_from_mapping():
    pitch = Pitch()
    obs = points_from_mapping(
        {"center": [10, 20], "3.5,-2": [1, 2], "0,0,2.44": [5, 5], "left_corner_far": [None, None]},
        pitch,
    )
    assert [o.xyz for o in obs] == [(0.0, 0.0, 0.0), (3.5, -2.0, 0.0), (0.0, 0.0, 2.44)]
    with pytest.raises(ValueError):
        points_from_mapping({"nowhere": [1, 2]}, pitch)
