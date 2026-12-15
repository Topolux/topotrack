import numpy as np
import pytest
from helpers import true_camera

from topotrack.detect import BALL, PERSON, Detections, FileDetector, save_detections
from topotrack.pitch import Pitch
from topotrack.synthetic import SyntheticScene
from topotrack.team import (
    ROLE_GOALKEEPER,
    ROLE_PLAYER,
    ROLE_REFEREE,
    assign_roles,
    fit_teams,
    in_penalty_area,
    torso_color,
)
from topotrack.track import (
    BallTracker,
    GroundTracker,
    KalmanCV,
    TrackerConfig,
    foot_pixel_sigma,
    foot_points,
    interpolate_gaps,
    pixel_to_pitch_cov,
)
from topotrack.tracking import KIND_BALL, KIND_PERSON, track_frames


def test_pixel_to_pitch_cov_matches_monte_carlo():
    cam = true_camera("pinhole")
    uv = np.array([[960.0, 900.0], [960.0, 350.0]])
    sigma = np.array([[2.0, 3.0], [2.0, 3.0]])
    xy, cov, ok = pixel_to_pitch_cov(cam, uv, sigma)
    assert ok.all()
    rng = np.random.default_rng(0)
    for k in range(2):
        samples = uv[k] + rng.normal(0, 1, (4000, 2)) * sigma[k]
        pts, _ = cam.pixel_to_pitch(samples)
        emp = np.cov(pts.T)
        np.testing.assert_allclose(np.sqrt(np.diag(cov[k])), np.sqrt(np.diag(emp)), rtol=0.1)
    # Farther from the camera, one pixel covers more ground.
    assert np.trace(cov[1]) > 4 * np.trace(cov[0])


def test_foot_points_and_sigma():
    boxes = np.array([[10, 20, 30, 120]], float)
    np.testing.assert_allclose(foot_points(boxes), [[20, 120]])
    s = foot_pixel_sigma(boxes)
    assert s.shape == (1, 2) and (s > 0).all()


def test_kalman_learns_constant_velocity():
    kf = KalmanCV.start(np.zeros(2), np.eye(2) * 0.1)
    v = np.array([3.0, -1.0])
    for i in range(1, 60):
        kf.predict(0.04)
        kf.update(v * i * 0.04, np.eye(2) * 0.01)
    np.testing.assert_allclose(kf.velocity, v, atol=0.1)


def _scene_detections(scene, cam, miss_rate=0.1, jitter_px=1.5, seed=0):
    """Person and ball detections from the true boxes, with jitter and misses."""
    rng = np.random.default_rng(seed)
    out = []
    w, h = cam.image_size
    for i in range(scene.n_frames):
        boxes = []
        for x, y in scene.positions[i]:
            foot, ok1 = cam.project([[x, y, 0.0]])
            head, ok2 = cam.project([[x, y, 1.8]])
            if not (ok1[0] and ok2[0]):
                continue
            bh = foot[0, 1] - head[0, 1]
            b = [foot[0, 0] - 0.2 * bh, head[0, 1], foot[0, 0] + 0.2 * bh, foot[0, 1]]
            boxes.append(b)
        boxes = np.array(boxes, float) + rng.normal(0, jitter_px, (len(boxes), 4))
        keep = rng.random(len(boxes)) > miss_rate
        inside = (boxes[:, 0] > 0) & (boxes[:, 2] < w) & (boxes[:, 3] < h)
        boxes = boxes[keep & inside]
        scores = rng.uniform(0.55, 0.95, len(boxes))
        classes = np.full(len(boxes), PERSON)
        out.append(Detections(boxes, scores, classes))
    return out


def _gt_index(scene, cam, frame, xy):
    d = np.linalg.norm(scene.positions[frame] - xy, axis=1)
    return int(np.argmin(d)), float(np.min(d))


def test_ground_tracker_keeps_identities():
    cam = true_camera("pinhole")
    scene = SyntheticScene(n_frames=75, players_per_team=5, seed=3)
    dets = _scene_detections(scene, cam, miss_rate=0.15)
    tracker = GroundTracker(cam, scene.fps, TrackerConfig(min_hits=2))
    owner = {}  # track id -> set of ground-truth indices
    errors = []
    for i, d in enumerate(dets):
        for s in tracker.update(d):
            k, err = _gt_index(scene, cam, i, s.xy)
            owner.setdefault(s.track_id, set()).add(k)
            errors.append(err)
    # No track jumps between people.
    assert all(len(v) == 1 for v in owner.values()), owner
    # Every visible person has exactly one track.
    covered = [next(iter(v)) for v in owner.values()]
    assert len(covered) == len(set(covered))
    assert np.median(errors) < 0.3
    assert np.percentile(errors, 95) < 1.0


def test_ground_tracker_survives_short_occlusion():
    cam = true_camera("pinhole")
    scene = SyntheticScene(n_frames=60, players_per_team=3, seed=1)
    dets = _scene_detections(scene, cam, miss_rate=0.0)
    # Remove every detection in frames 20..29 (a full occlusion of 10 frames).
    for i in range(20, 30):
        dets[i] = Detections.empty()
    tracker = GroundTracker(cam, scene.fps, TrackerConfig(min_hits=2, max_age=15))
    before, after = {}, {}
    for i, d in enumerate(dets):
        states = tracker.update(d)
        if i == 19:
            before = {s.track_id: _gt_index(scene, cam, i, s.xy)[0] for s in states}
        if i == 40:
            after = {s.track_id: _gt_index(scene, cam, i, s.xy)[0] for s in states if s.detected}
    # Everyone tracked before the occlusion keeps the same id after it. A person who
    # walks into view meanwhile gets a new id.
    assert len(before) >= 6
    assert all(after.get(tid) == k for tid, k in before.items())


def test_ball_tracker_ignores_far_distractors():
    bt = BallTracker()
    true = np.array([[100 + 5 * i, 200 + 2 * i] for i in range(20)], float)
    chosen = []
    for i, c in enumerate(true):
        boxes = [np.r_[c - 3, c + 3]]
        scores = [0.5]
        if i >= 5:  # a brighter false ball far away
            boxes.append(np.array([900, 100, 906, 106.0]))
            scores.append(0.8)
        d = Detections(np.array(boxes), np.array(scores), np.full(len(boxes), BALL))
        uv, _ = bt.update(d)
        chosen.append(uv)
    np.testing.assert_allclose(np.array(chosen), true, atol=1e-6)


def test_interpolate_gaps():
    f, v, interp = interpolate_gaps(
        np.array([0, 1, 4, 20]), np.array([[0.0], [1.0], [4.0], [20.0]]), 3
    )
    assert f.tolist() == [0, 1, 2, 3, 4, 20]
    np.testing.assert_allclose(v.ravel(), [0, 1, 2, 3, 4, 20])
    assert interp.tolist() == [False, False, True, True, False, False]


def test_penalty_area_lookup():
    pitch = Pitch()
    pts = np.array([[-48, 0], [48, 5], [0, 0], [-48, 30]], float)
    assert in_penalty_area(pts, pitch).tolist() == [-1, 1, 0, 0]


def test_assign_roles_from_votes():
    pitch = Pitch()
    tids = np.repeat(np.arange(1, 6), 10)
    teams = np.repeat([0, 0, 1, -1, -1], 10)
    xy = np.zeros((50, 2))
    xy[tids == 1] = [-20, 0]
    xy[tids == 2] = [-10, 5]
    xy[tids == 3] = [15, 0]
    xy[tids == 4] = [-47, 1]  # in the left penalty area: team 0's keeper
    xy[tids == 5] = [0, -3]  # referee
    roles = assign_roles(tids, teams, xy, pitch)
    assert roles[1].role == ROLE_PLAYER and roles[1].team == 0
    assert roles[3].team == 1
    assert roles[4].role == ROLE_GOALKEEPER and roles[4].team == 0
    assert roles[5].role == ROLE_REFEREE and roles[5].team == -1


def test_torso_color_ignores_grass():
    img = np.zeros((100, 60, 3), np.uint8)
    img[:] = (40, 160, 40)  # grass green, BGR
    img[20:45, 20:40] = (40, 40, 200)  # red shirt, BGR
    c = torso_color(img, np.array([0, 0, 60, 100]))
    red = torso_color(
        np.full((10, 10, 3), (40, 40, 200), np.uint8), np.array([0, 0, 10, 10]), min_pixels=1
    )
    np.testing.assert_allclose(c, red, atol=2)


def test_fit_teams_separates_two_colors():
    rng = np.random.default_rng(0)
    a = rng.normal([60, 170, 150], 3, (40, 3))
    b = rng.normal([230, 128, 128], 3, (40, 3))
    ref = rng.normal([20, 128, 128], 3, (6, 3))
    model = fit_teams(np.vstack([a, b, ref]))
    ta, tb, tr = model.classify(a), model.classify(b), model.classify(ref)
    assert len(set(ta)) == 1 and len(set(tb)) == 1 and ta[0] != tb[0]
    assert (tr == -1).all()


@pytest.mark.parametrize("model", ["pinhole", "panorama"])
def test_track_frames_end_to_end(tmp_path, model):
    cam = true_camera(model)
    scene = SyntheticScene(n_frames=40, players_per_team=4, seed=5)
    frames, person_dets, ball_dets = [], [], []
    for i, img, boxes, ball_box in scene.frames(cam):
        frames.append((i, img))
        w, h = cam.image_size
        ok = np.isfinite(boxes).all(axis=1)
        ok[ok] = (boxes[ok, 0] >= 0) & (boxes[ok, 2] < w) & (boxes[ok, 3] < h)
        person_dets.append(Detections(boxes[ok], np.full(ok.sum(), 0.9), np.full(ok.sum(), PERSON)))
        if np.isfinite(ball_box).all() and i % 7 != 3:  # the ball is missed now and then
            ball_dets.append(Detections(ball_box[None], np.array([0.6]), np.array([BALL])))
        else:
            ball_dets.append(Detections.empty())
    all_dets = [Detections.concat([p, b]) for p, b in zip(person_dets, ball_dets)]
    path = tmp_path / "dets.parquet"
    save_detections(path, [f for f, _ in frames], all_dets)

    result = track_frames(frames, cam, FileDetector(path), scene.fps, scene.pitch)
    kinds = result.column("kind")
    assert (kinds == KIND_BALL).sum() == scene.n_frames  # gaps are filled
    persons = kinds == KIND_PERSON
    tids = result.column("track_id")[persons]
    teams = result.column("team")[persons]
    roles = result.column("role")[persons]
    x = result.column("x")[persons]
    y = result.column("y")[persons]
    frame = result.column("frame")[persons]
    # Map each track to the person it follows and compare teams and roles.
    for tid in np.unique(tids):
        sel = tids == tid
        k, err = _gt_index(scene, cam, frame[sel][-1], np.array([x[sel][-1], y[sel][-1]]))
        assert err < 0.5
        assert roles[sel][0] == scene.roles[k], (tid, roles[sel][0], scene.roles[k])
        assert teams[sel][0] == scene.team[k]
    out = tmp_path / "tracks.parquet"
    result.save(out)
    import pyarrow.parquet as pq

    assert pq.read_table(out).num_rows == len(result)


def test_rts_smoother_reduces_error():
    from topotrack.track import GroundTracker as _GT

    cam = true_camera("pinhole")
    scene = SyntheticScene(n_frames=80, players_per_team=3, seed=7)
    dets = _scene_detections(scene, cam, miss_rate=0.1, jitter_px=3.0, seed=1)
    tracker = _GT(cam, scene.fps, TrackerConfig(min_hits=2))
    for i, d in enumerate(dets):
        tracker.update(d, i)
    from topotrack.track import rts_smooth

    filt_err, smooth_err, speed_err = [], [], []
    true_vel = np.gradient(scene.positions, 1 / scene.fps, axis=0)
    for t in tracker.confirmed_tracks():
        xs, _ = rts_smooth(t.history, scene.fps, tracker.cfg.accel_sigma)
        for h, x in zip(t.history, xs):
            if not h.detected or h.frame < 10:
                continue
            k, _ = _gt_index(scene, cam, h.frame, x[:2])
            filt_err.append(np.linalg.norm(h.x_filt[:2] - scene.positions[h.frame, k]))
            smooth_err.append(np.linalg.norm(x[:2] - scene.positions[h.frame, k]))
            speed_err.append(abs(np.hypot(*x[2:]) - np.hypot(*true_vel[h.frame, k])))
    assert np.mean(smooth_err) < 0.85 * np.mean(filt_err)
    assert np.median(speed_err) < 0.5


def test_tracks_start_at_first_detection_and_roundtrip(tmp_path):
    cam = true_camera("pinhole")
    scene = SyntheticScene(n_frames=30, players_per_team=3, seed=4)
    dets = _scene_detections(scene, cam, miss_rate=0.0)
    path = tmp_path / "dets.parquet"
    save_detections(path, list(range(scene.n_frames)), dets)
    frames = [(i, np.zeros((1080, 1920, 3), np.uint8)) for i in range(scene.n_frames)]
    result = track_frames(frames, cam, FileDetector(path), scene.fps, scene.pitch)
    persons = result.column("kind") == KIND_PERSON
    # With min_hits=3 a track is confirmed on its third frame, but smoothing fills in
    # its first frames too.
    assert result.column("frame")[persons].min() == 0
    assert np.all(np.diff(result.column("frame")) >= 0)
    out = tmp_path / "tracks.parquet"
    result.save(out)
    from topotrack.tracking import load_tracks

    back = load_tracks(out)
    assert back.fps == scene.fps and len(back) == len(result)
    np.testing.assert_allclose(back.column("x"), result.column("x"))
    csv = tmp_path / "tracks.csv"
    result.save(csv)
    assert len(load_tracks(csv, fps=25.0)) == len(result)


def _box_at(cam, x, y, height=1.8):
    """Pixel box of a person standing at pitch point (x, y)."""
    uv, _ = cam.project([[x, y, 0.0], [x, y, height]])
    (u0, v0), (_, v1) = uv
    h = abs(v0 - v1)
    return [u0 - 0.2 * h, v1, u0 + 0.2 * h, v0]


def test_ground_tracker_drops_people_off_the_pitch():
    cam = true_camera("pinhole")
    pitch = Pitch()
    tracker = GroundTracker(cam, 25, TrackerConfig(min_hits=1), pitch)
    # One player on the pitch and one person 10 m beyond the touchline.
    for f in range(5):
        boxes = np.array([_box_at(cam, 5 + 0.1 * f, 0), _box_at(cam, 10, pitch.width / 2 + 10)])
        dets = Detections(boxes, np.full(2, 0.9), np.full(2, PERSON))
        out = tracker.update(dets, frame=f)
    assert len(out) == 1
    assert abs(out[0].xy[1]) < 1
    # With no margin both are tracked.
    tracker = GroundTracker(cam, 25, TrackerConfig(min_hits=1, pitch_margin=None), pitch)
    for f in range(5):
        boxes = np.array([_box_at(cam, 5 + 0.1 * f, 0), _box_at(cam, 10, pitch.width / 2 + 10)])
        out = tracker.update(Detections(boxes, np.full(2, 0.9), np.full(2, PERSON)), frame=f)
    assert len(out) == 2


def test_ground_tracker_drops_uncertain_measurements():
    cam = true_camera("pinhole")
    boxes = np.array([_box_at(cam, 5, 0), _box_at(cam, 40, 25)])
    dets = Detections(boxes, np.full(2, 0.9), np.full(2, PERSON))
    _, cov, ok = GroundTracker(cam, 25, TrackerConfig(max_measurement_sigma=1e9))._measure(dets)
    assert ok.all()
    worst = np.sqrt(np.linalg.eigvalsh(cov).max(axis=1))
    limit = float(worst.mean())
    _, _, ok = GroundTracker(cam, 25, TrackerConfig(max_measurement_sigma=limit))._measure(dets)
    assert ok.tolist() == [worst[0] <= limit, worst[1] <= limit]
    assert not ok.all()
