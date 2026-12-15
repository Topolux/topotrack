import numpy as np
import pytest

from topotrack.pitch import CIRCLE_RADIUS, Arc, Pitch, Segment


def test_default_dimensions_and_keypoints():
    p = Pitch()
    assert p.keypoints["right_corner_far"] == (52.5, 34.0)
    assert p.keypoints["left_penalty_spot"] == (-41.5, 0.0)
    # Penalty arc meets the penalty area line 9.15 m from the spot.
    x, y = p.keypoints["left_arc_far"]
    sx, sy = p.keypoints["left_penalty_spot"]
    assert np.hypot(x - sx, y - sy) == pytest.approx(CIRCLE_RADIUS)
    assert x == pytest.approx(-52.5 + 16.5)


def test_custom_size_and_validation():
    p = Pitch(100, 64)
    assert p.keypoints["left_corner_near"] == (-50.0, -32.0)
    with pytest.raises(ValueError):
        Pitch(60, 40)


def test_every_keypoint_lies_on_a_marking_or_is_a_spot():
    p = Pitch()
    spots = {"center", "left_penalty_spot", "right_penalty_spot"}
    for name, xy in p.keypoints.items():
        if name in spots:
            continue
        d = min(
            float(np.linalg.norm(el.closest(np.array([xy]))[0] - xy)) for el in p.elements.values()
        )
        assert d < 1e-9, name


def test_segment_and_arc_geometry():
    s = Segment("s", (0, 0), (10, 0))
    np.testing.assert_allclose(
        s.closest(np.array([[5, 3], [-2, 1], [12, -1]])), [[5, 0], [0, 0], [10, 0]]
    )
    a = Arc("a", (0, 0), 2.0, -np.pi / 4, np.pi / 4)
    c = a.closest(np.array([[3.0, 0.0], [0.0, 3.0]]))
    np.testing.assert_allclose(c[0], [2, 0])
    np.testing.assert_allclose(c[1], [np.sqrt(2), np.sqrt(2)])
    t = a.tangent(np.array([[2.0, 0.0]]))
    np.testing.assert_allclose(np.abs(t[0]), [0, 1])


def test_sample_covers_all_elements():
    p = Pitch()
    pts, idx = p.sample(1.0)
    assert set(np.unique(idx)) == set(range(len(p.elements)))
    assert p.contains(pts, margin=1e-6).all()
