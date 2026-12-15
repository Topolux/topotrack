"""Runs the real RF-DETR detector. Needs the detect extra and downloads the RF-DETR
nano weights (Apache-2.0), so it only runs when TOPOTRACK_DETECTOR_TEST=1."""

import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("TOPOTRACK_DETECTOR_TEST") != "1",
    reason="set TOPOTRACK_DETECTOR_TEST=1 to run the real detector",
)


def test_rfdetr_nano_runs_on_a_frame():
    from topotrack.detect import BALL, PERSON, Detections, RFDETRDetector, TiledDetector

    det = RFDETRDetector("nano", device="cpu")
    frame = np.full((720, 1280, 3), (60, 140, 60), np.uint8)
    out = det(frame)
    assert isinstance(out, Detections)
    assert set(out.classes.tolist()) <= {PERSON, BALL}
    tiled = TiledDetector(det, tile=640, overlap=0.2)
    out = tiled(frame)
    assert out.boxes.shape[1] == 4
