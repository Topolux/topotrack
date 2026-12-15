import numpy as np
import pytest
from helpers import CASES, true_camera

from topotrack.camera import Camera, look_at, make_camera
from topotrack.pitch import Pitch


@pytest.mark.parametrize("model", sorted(CASES))
def test_project_unproject_roundtrip(model):
    cam = true_camera(model)
    pts, _ = Pitch().sample(1.0)
    uv, ok = cam.project(pts)
    assert ok.mean() > 0.8
    xy, valid = cam.pixel_to_pitch(uv[ok])
    assert valid.all()
    np.testing.assert_allclose(xy, pts[ok], atol=1e-8)


@pytest.mark.parametrize("model", sorted(CASES))
def test_rays_point_at_3d_points(model):
    cam = true_camera(model)
    xyz = np.array([[10.0, 5.0, 1.8], [-30.0, 20.0, 0.0], [0.0, 0.0, 2.44]])
    uv, ok = cam.project(xyz)
    assert ok.all()
    d = cam.rays(uv)
    v = xyz - cam.center
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    np.testing.assert_allclose(d, v, atol=1e-9)


def test_pixel_above_horizon_is_invalid():
    cam = true_camera("pinhole")
    xy, valid = cam.pixel_to_pitch(np.array([[960.0, -2000.0]]))
    assert not valid[0]


def test_points_behind_camera_are_invalid():
    cam = true_camera("pinhole")
    _, ok = cam.project(np.array([[0.0, -200.0, 0.0]]))
    assert not ok[0]


@pytest.mark.parametrize("model", sorted(CASES))
def test_serialization_roundtrip(model):
    cam = true_camera(model)
    other = Camera.from_dict(cam.to_dict())
    assert type(other) is type(cam)
    np.testing.assert_allclose(other.get_params(), cam.get_params())


def test_look_at_orientation():
    cam = look_at(make_camera("pinhole", (1000, 500)), (0, -50, 10), (0, 0, 0))
    np.testing.assert_allclose(cam.center, [0, -50, 10], atol=1e-9)
    uv, _ = cam.project(np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]]))
    np.testing.assert_allclose(uv[0], [500, 250], atol=1e-6)
    assert uv[1, 0] > uv[0, 0]  # +x is to the right
    assert uv[2, 1] < uv[0, 1]  # +y is farther away, higher in the image


def test_unknown_model():
    with pytest.raises(ValueError):
        make_camera("orthographic", (10, 10))


def test_panorama_wraps_more_than_180_degrees():
    cam = make_camera("panorama", (4000, 1000), f=4000 / np.deg2rad(200))
    look_at(cam, (0, -20, 8), (0, 0, 0))
    pts = np.array([[-60.0, -18.0], [60.0, -18.0]])  # nearly beside the camera
    uv, ok = cam.project(pts)
    assert ok.all() and uv[0, 0] < 500 and uv[1, 0] > 3500
