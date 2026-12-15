import json

import cv2
import numpy as np
import pytest
from helpers import true_camera

from topotrack.birdseye import (
    BirdseyeRenderer,
    heatmap_image,
    team_colors_bgr,
    write_birdseye_video,
)
from topotrack.detect import BALL, PERSON, Detections, FileDetector, save_detections
from topotrack.metrics import SpeedZones, ball_stats, heatmap, team_stats, track_stats
from topotrack.pitch import Pitch
from topotrack.synthetic import SyntheticScene
from topotrack.team import TeamModel
from topotrack.tracking import COLUMNS, TrackingResult


def _result_from_paths(paths, fps=25.0, teams=None, roles=None):
    """TrackingResult from {track_id: (frames, xy)} with exact velocities."""
    rows = {c: [] for c in COLUMNS}
    for tid, (frames, xy) in paths.items():
        v = np.gradient(xy, 1 / fps, axis=0)
        for f, p, vel in zip(frames, xy, v):
            row = dict(
                frame=int(f), time=f / fps, track_id=tid, kind="person",
                team=(teams or {}).get(tid, 0), role=(roles or {}).get(tid, "player"),
                x=p[0], y=p[1], vx=vel[0], vy=vel[1], speed=float(np.hypot(*vel)),
                x0=0.0, y0=0.0, x1=1.0, y1=1.0, score=0.9, detected=True, interpolated=False,
            )  # fmt: skip
            for c in COLUMNS:
                rows[c].append(row[c])
    cols = {c: np.asarray(v) for c, v in rows.items()}
    cols["role"] = cols["role"].astype(object)
    return TrackingResult(fps, cols)


def test_track_stats_distance_speed_and_sprints():
    fps = 25.0
    f = np.arange(0, 101)  # 4 s
    jog = np.column_stack([-20 + 5.0 * f / fps, np.zeros_like(f, float)])  # 5 m/s
    sprint = np.column_stack([np.zeros_like(f, float), -30 + 8.0 * f / fps])  # 8 m/s
    # 8 m/s only for half a second: not a sprint by the 1 s rule
    burst_speed = np.where((f >= 40) & (f < 52), 8.0, 3.0)
    burst = np.column_stack([np.cumsum(burst_speed) / fps, np.full(len(f), 10.0)])
    res = _result_from_paths({1: (f, jog), 2: (f, sprint), 3: (f, burst)}, fps)
    stats = {s.track_id: s for s in track_stats(res, SpeedZones())}
    assert stats[1].distance_m == pytest.approx(20.0, abs=0.01)
    assert stats[1].sprints == 0 and stats[1].high_intensity_m == 0
    assert stats[1].mean_speed_ms == pytest.approx(5.0, abs=0.01)
    assert stats[2].distance_m == pytest.approx(32.0, abs=0.01)
    assert stats[2].sprints == 1
    assert stats[2].sprint_m == pytest.approx(32.0, abs=0.01)
    assert stats[2].max_speed_ms == pytest.approx(8.0, abs=0.01)
    assert stats[3].sprints == 0
    assert 0 < stats[3].sprint_m < 6


def test_speeds_are_clipped():
    f = np.arange(0, 26)
    xy = np.column_stack([30.0 * f / 25.0, np.zeros(26)])  # 30 m/s: a tracking error
    s = track_stats(_result_from_paths({1: (f, xy)}))[0]
    assert s.max_speed_ms == 12.0
    assert s.distance_m == pytest.approx(12.0, abs=0.01)


def test_team_stats_shape():
    f = np.arange(0, 10)
    paths = {
        i: (f, np.tile([x, y], (10, 1)).astype(float))
        for i, (x, y) in enumerate([(-30, -10), (-20, 10), (-10, 0), (10, 0)], start=1)
    }
    res = _result_from_paths(paths, teams={1: 0, 2: 0, 3: 0, 4: 1})
    t0, t1 = team_stats(res, track_stats(res))
    assert t0["mean_length_m"] == pytest.approx(20.0)
    assert t0["mean_width_m"] == pytest.approx(20.0)
    assert t0["mean_centroid_x_m"] == pytest.approx(-20.0)
    assert t1["mean_length_m"] is None  # fewer than 3 players


def test_ball_stats_and_heatmap():
    res = _result_from_paths({1: (np.arange(5), np.zeros((5, 2)))})
    assert ball_stats(res, 5)["frames_with_ball"] == 0
    counts, xe, ye = heatmap(np.array([[0.2, 0.2], [0.3, 0.1], [40.5, -20.5]]), Pitch())
    assert counts.sum() == 3
    assert len(xe) == 106 and len(ye) == 69


def test_team_colors_from_model():
    red_lab = cv2.cvtColor(np.uint8([[[40, 40, 200]]]), cv2.COLOR_BGR2LAB)[0, 0]
    white_lab = cv2.cvtColor(np.uint8([[[240, 240, 240]]]), cv2.COLOR_BGR2LAB)[0, 0]
    model = TeamModel(np.array([red_lab, white_lab], float), 3.0)
    c = team_colors_bgr(model)
    np.testing.assert_allclose(c[0], (40, 40, 200), atol=3)
    assert len(team_colors_bgr(None)) == 2


def test_birdseye_frame_and_video(tmp_path):
    pitch = Pitch()
    f = np.arange(0, 20)
    res = _result_from_paths(
        {1: (f, np.column_stack([f * 0.2, np.zeros(20)])), 2: (f, np.tile([-30.0, 20], (20, 1)))},
        teams={1: 0, 2: 1},
    )
    r = BirdseyeRenderer(res, pitch, px_per_m=6, labels=False)
    img = r.draw(10)
    u, v = r.canvas.to_px([[2.0, 0.0]])[0]
    assert tuple(img[int(v), int(u)]) == tuple(r.teams_bgr[0])
    assert (img != r.background).any()
    path = tmp_path / "birdseye.mp4"
    assert write_birdseye_video(res, pitch, path, px_per_m=4) == 20
    cap = cv2.VideoCapture(str(path))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 20
    cap.release()


def test_heatmap_image():
    pitch = Pitch()
    xy = np.random.default_rng(0).normal([-20, 5], 3, (500, 2))
    img = heatmap_image(xy, pitch, px_per_m=5)
    blank = heatmap_image(np.zeros((0, 2)), pitch, px_per_m=5)
    assert img.shape == blank.shape
    assert np.abs(img.astype(int) - blank).sum() > 0


def _write_scene_video(tmp_path, cam, scene):
    video = tmp_path / "match.avi"
    w, h = cam.image_size
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), scene.fps, (w, h))
    frames, dets = [], []
    for i, img, boxes, ball_box in scene.frames(cam):
        writer.write(img)
        ok = np.isfinite(boxes).all(axis=1)
        ok[ok] = (boxes[ok, 0] >= 0) & (boxes[ok, 2] < w) & (boxes[ok, 3] < h)
        d = [Detections(boxes[ok], np.full(ok.sum(), 0.9), np.full(ok.sum(), PERSON))]
        if np.isfinite(ball_box).all():
            d.append(Detections(ball_box[None], np.array([0.7]), np.array([BALL])))
        frames.append(i)
        dets.append(Detections.concat(d))
    writer.release()
    save_detections(tmp_path / "dets.parquet", frames, dets)
    return video


def test_run_pipeline_with_given_calibration(tmp_path):
    from topotrack.cli import main

    cam = true_camera("pinhole")
    scene = SyntheticScene(n_frames=30, players_per_team=4, seed=8)
    video = _write_scene_video(tmp_path, cam, scene)
    calib = tmp_path / "given.json"
    calib.write_text(json.dumps({"camera": cam.to_dict(), "pitch": scene.pitch.to_dict()}))
    out = tmp_path / "results"
    rc = main(
        [
            "run", str(video), "--calibration", str(calib), "--detections",
            str(tmp_path / "dets.parquet"), "--out", str(out), "--csv",
        ]
    )  # fmt: skip
    assert rc == 0
    for name in ("calibration.json", "tracks.parquet", "tracks.csv", "report.json",
                 "birdseye.mp4", "heatmap_team0.png", "heatmap_team1.png"):  # fmt: skip
        assert (out / name).exists(), name
    report = json.loads((out / "report.json").read_text())
    assert report["video"]["frames_processed"] == 30
    assert report["ball"]["frames_with_ball"] == 30
    roles = {t["role"] for t in report["tracks"]}
    assert {"player", "goalkeeper", "referee"} <= roles
    assert all(t["distance_m"] > 0 for t in report["teams"])
    # Distances match the synthetic motion.
    true_dist = np.linalg.norm(np.diff(scene.positions, axis=0), axis=2).sum(axis=0)
    got = sorted(t["distance_m"] for t in report["tracks"])
    w, h = cam.image_size
    visible = []
    for k in range(scene.positions.shape[1]):
        uv, ok = cam.project(np.column_stack([scene.positions[:, k], np.zeros(30)]))
        if ok.all() and (uv[:, 0] > 5).all() and (uv[:, 0] < w - 5).all():
            visible.append(true_dist[k])
    assert len(got) == len(visible)
    np.testing.assert_allclose(got, sorted(visible), rtol=0.1, atol=0.3)


@pytest.mark.slow
def test_run_pipeline_with_automatic_calibration(tmp_path):
    from topotrack.pipeline import run_pipeline

    cam = true_camera("panorama")
    scene = SyntheticScene(n_frames=20, players_per_team=3, seed=9)
    video = _write_scene_video(tmp_path, cam, scene)
    out = run_pipeline(
        video, tmp_path / "res", FileDetector(tmp_path / "dets.parquet"), model="panorama",
        log=lambda s: None,
    )  # fmt: skip
    assert out.report["calibration"]["method"] == "auto"
    assert out.report["calibration"]["quality"]["line_rms_px"] < 3.0
    assert (tmp_path / "res" / "calibration_overlay.jpg").exists()
