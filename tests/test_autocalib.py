import numpy as np
import pytest
from helpers import ground_error, true_camera, visible_keypoints

from topotrack.autocalib import (
    AutoCalibrationError,
    auto_calibrate,
    centerline_pixels,
    grass_mask,
    line_mask,
    median_background,
)
from topotrack.synthetic import draw_players, render_pitch


def test_median_background_removes_moving_objects():
    rng = np.random.default_rng(0)
    base = np.full((60, 80, 3), 100, np.uint8)
    frames = []
    for _ in range(9):
        f = base.copy()
        y, x = rng.integers(0, 50), rng.integers(0, 70)
        f[y : y + 10, x : x + 10] = 255
        frames.append(f)
    np.testing.assert_array_equal(median_background(frames), base)


def test_line_mask_finds_markings():
    cam = true_camera("pinhole")
    img = render_pitch(cam)
    grass = grass_mask(img)
    mask = line_mask(img, grass)
    assert grass.mean() / 255 > 0.3
    # Most projected marking samples are on or next to detected pixels.
    from topotrack.autocalib import line_support
    from topotrack.pitch import Pitch

    assert line_support(cam, mask, Pitch(), tol_px=3) > 0.9
    # Center lines are much thinner than the mask.
    assert len(centerline_pixels(mask)) < 0.6 * np.count_nonzero(mask)


def test_points_plus_lines_is_fast_and_accurate():
    cam = true_camera("pinhole")
    img = render_pitch(cam)
    rng = np.random.default_rng(4)
    draw_players(img, cam, rng.uniform([-40, -25], [40, 25], (14, 2)), [(0, 0, 200)] * 14)
    pts = visible_keypoints(cam, noise=1.0, seed=5)[::5]
    assert len(pts) >= 4
    res = auto_calibrate(img, "pinhole", points=pts)
    assert res.method == "points+lines"
    assert ground_error(cam, res.camera) < 0.15


def test_auto_panorama():
    cam = true_camera("panorama")
    res = auto_calibrate(render_pitch(cam), "panorama", search_iterations=120)
    assert res.method == "auto"
    assert ground_error(cam, res.camera) < 0.15


@pytest.mark.slow
@pytest.mark.parametrize("model", ["pinhole", "fisheye"])
def test_auto_full_search(model):
    cam = true_camera(model)
    res = auto_calibrate(render_pitch(cam), model)
    assert ground_error(cam, res.camera) < 0.15


def test_collinear_points_are_rejected():
    from topotrack.calibration import calibrate

    cam = true_camera("pinhole")
    on_halfway = [o for o in visible_keypoints(cam) if o.xyz[0] == 0.0]
    assert len(on_halfway) >= 4
    with pytest.raises(ValueError, match="one line"):
        calibrate("pinhole", cam.image_size, on_halfway)


def test_blank_image_fails_cleanly():
    with pytest.raises(AutoCalibrationError):
        auto_calibrate(np.zeros((200, 300, 3), np.uint8), "pinhole")
