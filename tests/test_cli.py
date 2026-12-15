import subprocess
import sys

import pytest

from topotrack import __version__
from topotrack.cli import main


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_no_command_prints_help(capsys):
    assert main([]) == 0
    assert "usage" in capsys.readouterr().out.lower()


def test_module_entry_point():
    out = subprocess.run(
        [sys.executable, "-m", "topotrack", "--version"], capture_output=True, text=True, check=True
    )
    assert __version__ in out.stdout


def test_keypoints_command(tmp_path, capsys):
    template = tmp_path / "points.json"
    diagram = tmp_path / "pitch.png"
    assert main(["keypoints", "--template", str(template), "--image", str(diagram)]) == 0
    out = capsys.readouterr().out
    assert "left_corner_near" in out
    assert diagram.exists() and template.exists()


def test_calibrate_command(tmp_path):
    import json

    import cv2
    from helpers import ground_error, true_camera, visible_keypoints

    from topotrack.calibration import load_calibration
    from topotrack.synthetic import render_pitch

    cam = true_camera("pinhole")
    image = tmp_path / "bg.png"
    cv2.imwrite(str(image), render_pitch(cam))
    pts = visible_keypoints(cam, noise=0.5, seed=7)
    used, check = pts[::3], pts[1::3]
    (tmp_path / "pts.json").write_text(json.dumps({"points": {p.name: list(p.uv) for p in used}}))
    (tmp_path / "chk.json").write_text(json.dumps({p.name: list(p.uv) for p in check}))
    out = tmp_path / "calibration.json"
    overlay = tmp_path / "overlay.jpg"
    code = main(
        [
            "calibrate",
            str(image),
            "--model",
            "pinhole",
            "--points",
            str(tmp_path / "pts.json"),
            "--check-points",
            str(tmp_path / "chk.json"),
            "-o",
            str(out),
            "--overlay",
            str(overlay),
        ]
    )
    assert code == 0 and overlay.exists()
    camera, _, raw = load_calibration(out)
    assert raw["method"] == "points+lines"
    assert raw["quality"]["check_rmse_m"] < 0.3
    assert ground_error(cam, camera) < 0.15


def test_track_command_with_saved_detections(tmp_path):
    import json

    import cv2
    import numpy as np
    import pyarrow.parquet as pq
    from helpers import true_camera

    from topotrack.detect import PERSON, Detections, save_detections
    from topotrack.synthetic import SyntheticScene

    cam = true_camera("pinhole")
    scene = SyntheticScene(n_frames=12, players_per_team=3, seed=2)
    video = tmp_path / "match.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, cam.image_size)
    frames, dets = [], []
    w, h = cam.image_size
    for i, img, boxes, _ in scene.frames(cam):
        writer.write(img)
        ok = np.isfinite(boxes).all(axis=1)
        ok[ok] = (boxes[ok, 0] >= 0) & (boxes[ok, 2] < w) & (boxes[ok, 3] < h)
        frames.append(i)
        dets.append(Detections(boxes[ok], np.full(ok.sum(), 0.9), np.full(ok.sum(), PERSON)))
    writer.release()
    save_detections(tmp_path / "dets.parquet", frames, dets)
    calib = tmp_path / "calibration.json"
    calib.write_text(json.dumps({"camera": cam.to_dict(), "pitch": scene.pitch.to_dict()}))
    out = tmp_path / "tracks.parquet"
    rc = main(
        [
            "track", str(video), "--calibration", str(calib),
            "--detections", str(tmp_path / "dets.parquet"), "-o", str(out),
        ]
    )  # fmt: skip
    assert rc == 0
    table = pq.read_table(out)
    assert table.num_rows > 0
    assert set(table.column("kind").to_pylist()) == {"person"}


def test_track_command_rejects_wrong_video_size(tmp_path, capsys):
    import json

    import cv2
    import numpy as np
    from helpers import true_camera

    cam = true_camera("pinhole")
    video = tmp_path / "small.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (320, 240))
    for _ in range(3):
        writer.write(np.zeros((240, 320, 3), np.uint8))
    writer.release()
    calib = tmp_path / "calibration.json"
    calib.write_text(json.dumps({"camera": cam.to_dict(), "pitch": {"length": 105, "width": 68}}))
    rc = main(["track", str(video), "--calibration", str(calib), "--detections", "x.parquet"])
    assert rc == 2
    assert "1920x1080" in capsys.readouterr().err
