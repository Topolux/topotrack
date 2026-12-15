import json

import numpy as np
import pytest

from topotrack.evaluate import (
    Sequence,
    align_pitch_frames,
    clear_mot,
    distance_similarity,
    evaluate_image,
    evaluate_pitch,
    hota,
    iou_similarity,
    load_mot,
    load_pitch_records,
    save_mot,
)


def _boxes_seq(n_frames=20, n_obj=4, shift=0.0, ids=None):
    frames, oids, boxes = [], [], []
    for f in range(n_frames):
        for k in range(n_obj):
            x = 100 * k + 2 * f + shift
            frames.append(f)
            oids.append(k + 1 if ids is None else ids(f, k))
            boxes.append([x, 50, x + 30, 130])
    return Sequence(np.array(frames), np.array(oids), np.array(boxes, float))


def test_perfect_tracking_scores_one():
    gt = _boxes_seq()
    pr = _boxes_seq(ids=lambda f, k: 10 + k)  # other id numbers, same identities
    img = evaluate_image(gt, pr)
    for key in ("HOTA", "DetA", "AssA", "LocA", "MOTA", "IDF1"):
        assert img[key] == pytest.approx(1.0), key
    assert img["IDSW"] == 0


def test_identity_swap_lowers_association_not_detection():
    gt = _boxes_seq()
    # Tracks 1 and 2 swap identities halfway.
    pr = _boxes_seq(ids=lambda f, k: {0: 2, 1: 1}.get(k, k + 1) if f >= 10 else k + 1)
    r = evaluate_image(gt, pr)
    assert r["DetA"] == pytest.approx(1.0)
    assert r["AssA"] < 0.9
    assert r["IDSW"] == 2
    assert r["IDF1"] == pytest.approx(0.75)
    assert r["MOTA"] == pytest.approx(1 - 2 / 80)


def test_missed_and_false_objects():
    gt = _boxes_seq(n_obj=4)
    pr = _boxes_seq(n_obj=3)  # object 4 never found
    extra = Sequence(np.arange(20), np.full(20, 99), np.tile([[900, 50, 930, 130]], (20, 1)))
    both = Sequence(
        np.r_[pr.frames, extra.frames], np.r_[pr.ids, extra.ids], np.r_[pr.values, extra.values]
    )
    r = clear_mot(gt, both, iou_similarity, 0.5)
    assert r["recall"] == pytest.approx(0.75)
    assert r["precision"] == pytest.approx(0.75)
    assert r["MOTA"] == pytest.approx(1 - (20 + 20) / 80)
    h = hota(gt, both, iou_similarity)
    assert h["DetA"] == pytest.approx(60 / 100)
    assert h["AssA"] == pytest.approx(1.0)


def test_hota_matches_reference_example():
    # One object in 4 frames; the tracker has two ids, each for 2 frames.
    gt = Sequence(np.arange(4), np.ones(4, int), np.tile([[0, 0, 10, 10.0]], (4, 1)))
    pr = Sequence(np.arange(4), np.array([1, 1, 2, 2]), np.tile([[0, 0, 10, 10.0]], (4, 1)))
    h = hota(gt, pr, iou_similarity)
    # DetA = 1; AssA = mean over TPs of TPA/(TPA+FNA+FPA) = 2/(2+2+0) = 0.5
    assert h["DetA"] == pytest.approx(1.0)
    assert h["AssA"] == pytest.approx(0.5)
    assert h["HOTA"] == pytest.approx(np.sqrt(0.5))


def test_pitch_metrics_and_team_accuracy():
    rng = np.random.default_rng(0)
    frames = np.repeat(np.arange(30), 6)
    ids = np.tile(np.arange(1, 7), 30)
    base = rng.uniform([-40, -25], [40, 25], (6, 2))
    xy = base[ids - 1] + 0.1 * frames[:, None]
    team_gt = np.array(["left", "left", "left", "right", "right", "right"], dtype=object)[ids - 1]
    gt = Sequence(frames, ids, xy, team_gt)
    noise = rng.normal(0, 0.3, xy.shape)
    team_pr = np.array([1, 1, 1, 0, 0, 0])[ids - 1]
    team_pr[0] = 0  # one wrong label
    pr = Sequence(frames, ids + 100, xy + noise, team_pr)
    r = evaluate_pitch(gt, pr)
    assert 0.3 < r["rmse_m"] < 0.55
    assert r["matched"] == 180
    assert r["team_accuracy"] == pytest.approx(179 / 180)
    assert r["mapping"] == {"left": 1, "right": 0}
    assert r["HOTA"] > 0.9 and r["IDF1"] == pytest.approx(1.0)


def test_distance_similarity_values():
    sim = distance_similarity(5.0)
    s = sim(np.array([[0.0, 0.0]]), np.array([[0.0, 0.0], [5.0, 0.0], [3.0, 4.0]]))
    np.testing.assert_allclose(s[0], [1.0, 0.05, 0.05])


def test_mot_file_roundtrip(tmp_path):
    seq = _boxes_seq(n_frames=3, n_obj=2)
    path = tmp_path / "gt.txt"
    save_mot(path, seq)
    first = path.read_text().splitlines()[0].split(",")
    assert first[0] == "1"  # MOT frames are 1-based
    back = load_mot(path)
    np.testing.assert_array_equal(back.frames, seq.frames)
    np.testing.assert_allclose(back.values, seq.values, atol=0.01)
    # Ignored ground truth boxes (class -1) are dropped.
    path.write_text("1,1,0,0,10,10,1,1,1\n1,2,0,0,10,10,1,-1,1\n")
    assert len(load_mot(path)) == 1
    # Tracker result files with -1 classes are kept.
    path.write_text("1,1,0,0,10,10,0.8,-1,-1,-1\n")
    assert len(load_mot(path)) == 1


def test_pitch_records_json_and_csv(tmp_path):
    recs = [
        {"image_id": 5, "player_id": "117092_L_9", "x": 1.5, "y": -2.0, "role": "player",
         "team_side": "left"},
        {"image_id": 5, "player_id": "117092_R_1", "x": -40.0, "y": 0.0, "role": "goalkeeper",
         "team_side": "right"},
        {"image_id": 6, "player_id": "117092_L_9", "x": 1.6, "y": -2.0},
        {"image_id": 6, "player_id": "ball", "x": None, "y": None},
    ]  # fmt: skip
    p = tmp_path / "gsr.json"
    p.write_text(json.dumps(recs))
    seq = load_pitch_records(p)
    assert len(seq) == 3
    assert seq.ids[0] == seq.ids[2] != seq.ids[1]
    assert seq.team[1] == "right"
    c = tmp_path / "gsr.csv"
    c.write_text("frame,track_id,x,y,team_side\n0,a,1,2,left\n1,a,1.1,2,left\n")
    s2 = load_pitch_records(c)
    assert s2.frames.tolist() == [0, 1] and s2.values.shape == (2, 2)


@pytest.mark.parametrize("corner", [False, True])
@pytest.mark.parametrize("sx,sy", [(1, 1), (-1, 1), (1, -1), (-1, -1)])
def test_align_pitch_frames(corner, sx, sy):
    rng = np.random.default_rng(1)
    frames = np.repeat(np.arange(10), 8)
    ours = rng.uniform([-45, -30], [45, 30], (80, 2))
    theirs = ours * np.array([sx, sy]) + (np.array([52.5, 34.0]) if corner else 0)
    gt = Sequence(frames, np.tile(np.arange(8), 10), theirs)
    pr = Sequence(frames, np.tile(np.arange(8), 10), ours)
    aligned, name = align_pitch_frames(gt, pr)
    np.testing.assert_allclose(aligned, ours, atol=1e-9)
    assert ("corner" in name) == corner


def test_evaluate_command_on_perfect_tracks(tmp_path, capsys):
    from topotrack.cli import main
    from topotrack.tracking import TrackingResult

    # Three people walking for 20 frames; the tracks are the ground truth itself.
    rows = []
    for f in range(20):
        for k in range(3):
            x, y = -20 + 10 * k + 0.2 * f, -5 + 5 * k
            u, v = 100 + 200 * k + 3 * f, 300 + 20 * k
            rows.append((f, k + 1, x, y, u, v))
    a = np.array(rows, float)
    n = len(a)
    cols = {
        "frame": a[:, 0].astype(int),
        "time": a[:, 0] / 25,
        "track_id": a[:, 1].astype(int),
        "kind": np.array(["person"] * n, dtype=object),
        "team": (a[:, 1].astype(int) - 1) % 2,
        "role": np.array(["player"] * n, dtype=object),
        "x": a[:, 2],
        "y": a[:, 3],
        "vx": np.full(n, 5.0),
        "vy": np.zeros(n),
        "speed": np.full(n, 5.0),
        "x0": a[:, 4] - 10,
        "y0": a[:, 5] - 40,
        "x1": a[:, 4] + 10,
        "y1": a[:, 5],
        "score": np.full(n, 0.9),
        "detected": np.ones(n, bool),
        "interpolated": np.zeros(n, bool),
    }
    tracks = tmp_path / "tracks.parquet"
    TrackingResult(25.0, cols).save(tracks)
    # MOTChallenge: 1-based frames, left, top, width, height.
    mot = tmp_path / "gt.txt"
    mot.write_text(
        "".join(
            f"{int(f) + 1},{int(i)},{u - 10},{v - 40},20,40,1,1,1\n" for f, i, _, _, u, v in rows
        )
    )
    # Game state records with the y axis flipped, which --align auto must find.
    recs = [
        {"frame": int(f), "track_id": int(i), "x": x, "y": -y, "team_side": "left"}
        for f, i, x, y, _, _ in rows
    ]
    pitch = tmp_path / "positions.json"
    pitch.write_text(json.dumps(recs))
    out = tmp_path / "evaluation.json"
    code = main(
        ["evaluate", str(tracks), "--mot-gt", str(mot), "--pitch-gt", str(pitch), "-o", str(out)]
    )
    assert code == 0
    report = json.loads(out.read_text())
    assert report["image"]["HOTA"] == pytest.approx(1.0)
    assert report["image"]["IDSW"] == 0
    assert report["pitch"]["HOTA"] == pytest.approx(1.0)
    assert report["pitch"]["rmse_m"] == pytest.approx(0.0, abs=1e-9)
    assert report["frames"] == [0, 19]
    capsys.readouterr()


def test_evaluate_command_needs_ground_truth(tmp_path, capsys):
    from topotrack.cli import main

    assert main(["evaluate", str(tmp_path / "tracks.parquet")]) == 2
    assert "--mot-gt" in capsys.readouterr().err
