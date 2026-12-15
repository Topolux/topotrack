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
