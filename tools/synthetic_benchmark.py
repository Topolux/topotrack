"""Tracking accuracy on synthetic matches, for each camera model.

This checks the tracking, smoothing and team code end to end, where the truth is known
exactly. The detections are made from the true boxes with pixel noise, missed
detections and false ones, so the numbers say nothing about a real detector on real
video. Real numbers need real data, see EVALUATION.md.

    python tools/synthetic_benchmark.py --frames 250 -o synthetic_benchmark.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from topotrack.camera import look_at, make_camera
from topotrack.detect import BALL, PERSON, Detections
from topotrack.evaluate import Sequence, evaluate_image, evaluate_pitch, sequences_from_tracks
from topotrack.synthetic import SyntheticScene
from topotrack.tracking import track_frames

CAMERAS = {
    "pinhole": ((1920, 1080), {"f": 1300, "k1": -0.12, "k2": 0.02}, (5, -55, 16)),
    "fisheye": ((1920, 1080), {"f": 560, "k1": 0.03, "k2": -0.01}, (0, -40, 12)),
    "panorama": ((3840, 1080), {"f": 1150, "aspect": 1.05}, (0, -42, 10)),
}


class NoisyDetector:
    """Detections from the true boxes: edge noise (a share of the box height), misses
    and false positives."""

    def __init__(self, jitter=0.03, miss=0.1, false_per_frame=1.0, ball_miss=0.3, seed=0):
        self.rng = np.random.default_rng(seed)
        self.jitter, self.miss, self.false, self.ball_miss = (
            jitter, miss, false_per_frame, ball_miss,
        )  # fmt: skip
        self.truth: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def make(self, boxes: np.ndarray, ball_box: np.ndarray, size) -> Detections:
        rng = self.rng
        w, h = size
        # Box edges are off by a few percent of the box height.
        hgt = (boxes[:, 3] - boxes[:, 1])[:, None] if len(boxes) else np.zeros((0, 1))
        b = boxes + rng.normal(0, 1, boxes.shape) * (self.jitter * hgt + 0.3)
        keep = rng.random(len(b)) > self.miss
        b = b[keep]
        scores = np.clip(rng.normal(0.8, 0.12, len(b)), 0.2, 0.99)
        n_false = rng.poisson(self.false)
        if n_false and len(boxes):
            hh = np.median(boxes[:, 3] - boxes[:, 1])
            x = rng.uniform(0, w - hh / 2, n_false)
            y = rng.uniform(h * 0.3, h - hh, n_false)
            fb = np.column_stack([x, y, x + hh / 2.5, y + hh])
            b = np.vstack([b, fb])
            scores = np.r_[scores, rng.uniform(0.2, 0.55, n_false)]
        parts = [Detections(b, scores, np.full(len(b), PERSON))]
        if np.isfinite(ball_box).all() and rng.random() > self.ball_miss:
            parts.append(Detections(ball_box[None], np.array([0.5]), np.array([BALL])))
        return Detections.concat(parts)


def run(model: str, n_frames: int, seed: int) -> dict:
    size, intr, pos = CAMERAS[model]
    cam = look_at(make_camera(model, size, **intr), pos, (3, 2, 0), roll=0.02)
    scene = SyntheticScene(n_frames=n_frames, players_per_team=10, seed=seed)
    det = NoisyDetector(seed=seed)
    w, h = size
    frames, dets = [], {}
    gt_f, gt_id, gt_box, gt_xy, gt_team = [], [], [], [], []
    side = {0: "left", 1: "right", -1: None}
    for i, img, boxes, ball_box in scene.frames(cam, seed=seed):
        ok = np.isfinite(boxes).all(axis=1)
        ok[ok] = (boxes[ok, 0] >= 0) & (boxes[ok, 2] < w) & (boxes[ok, 1] >= 0) & (boxes[ok, 3] < h)
        dets[i] = det.make(boxes[ok], ball_box, size)
        frames.append((i, img))
        for k in np.flatnonzero(ok):
            gt_f.append(i)
            gt_id.append(k)
            gt_box.append(boxes[k])
            gt_xy.append(scene.positions[i, k])
            gt_team.append(side[int(scene.team[k])])
    t0 = time.perf_counter()

    by_frame = iter(dets[i] for i, _ in frames)
    result = track_frames(frames, cam, lambda _img: next(by_frame), scene.fps, scene.pitch)
    seconds = time.perf_counter() - t0
    image, pitch = sequences_from_tracks(result)
    f = np.array(gt_f)
    ids = np.array(gt_id)
    gt_img = Sequence(f, ids, np.array(gt_box))
    gt_pitch = Sequence(f, ids, np.array(gt_xy), np.array(gt_team, dtype=object))
    frames_idx = np.arange(n_frames)
    out = {
        "camera": model,
        "frames": n_frames,
        "people": int(scene.positions.shape[1]),
        "tracking_seconds": round(seconds, 2),
        "image": evaluate_image(gt_img, image, frames_idx),
        "pitch": evaluate_pitch(gt_pitch, pitch, frames=frames_idx),
    }
    roles = {}
    kind = result.column("kind")
    for tid in np.unique(result.column("track_id")[kind == "person"]):
        sel = (result.column("track_id") == tid) & (kind == "person")
        k = int(np.argmin(np.linalg.norm(
            scene.positions[result.column("frame")[sel][0]]
            - [result.column("x")[sel][0], result.column("y")[sel][0]], axis=1,
        )))  # fmt: skip
        roles[int(tid)] = (str(result.column("role")[sel][0]), str(scene.roles[k]))
    out["role_accuracy"] = float(np.mean([a == b for a, b in roles.values()])) if roles else 0.0
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", nargs="+", default=list(CAMERAS))
    ap.add_argument("-o", "--output")
    args = ap.parse_args(argv)
    results = [run(m, args.frames, args.seed) for m in args.models]
    text = json.dumps(results, indent=2, default=str)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(text)
    keys = [("image", "HOTA"), ("image", "MOTA"), ("image", "IDF1"), ("pitch", "HOTA"),
            ("pitch", "rmse_m"), ("pitch", "team_accuracy")]  # fmt: skip
    print("camera    " + "  ".join(f"{a}.{b}" for a, b in keys) + "  roles")
    for r in results:
        vals = "  ".join(f"{r[a].get(b, float('nan')):>{len(a) + len(b) + 1}.3f}" for a, b in keys)
        print(f"{r['camera']:<9} {vals}  {r['role_accuracy']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
