"""Video and image input."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class VideoInfo:
    path: Path
    width: int
    height: int
    fps: float
    frame_count: int

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height


def is_image(path: str | Path) -> bool:
    return Path(path).suffix.lower() in IMAGE_SUFFIXES


def read_image(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image {path}")
    return img


def video_info(path: str | Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video {path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        return VideoInfo(
            Path(path),
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            float(fps) if fps > 0 else 25.0,
            int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        cap.release()


def iter_frames(
    path: str | Path, start: int = 0, stop: int | None = None, step: int = 1
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield ``(frame_index, frame)`` for frames ``start, start + step, ...`` before ``stop``."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video {path}")
    try:
        if start:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        idx = start
        while stop is None or idx < stop:
            ok, frame = cap.read()
            if not ok:
                break
            if (idx - start) % step == 0:
                yield idx, frame
            idx += 1
    finally:
        cap.release()


def sample_frames(path: str | Path, n: int = 40, max_frames: int | None = None) -> list[np.ndarray]:
    """Read ``n`` frames spread evenly over the video (or its first ``max_frames``)."""
    info = video_info(path)
    total = info.frame_count if info.frame_count > 0 else None
    if max_frames is not None:
        total = min(total, max_frames) if total else max_frames
    if not total:
        frames = [f for _, f in iter_frames(path)]
        idx = np.linspace(0, len(frames) - 1, min(n, len(frames))).astype(int)
        return [frames[i] for i in idx]
    wanted = set(np.linspace(0, total - 1, min(n, total)).astype(int).tolist())
    cap = cv2.VideoCapture(str(path))
    out = []
    try:
        for i in sorted(wanted):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, frame = cap.read()
            if ok:
                out.append(frame)
    finally:
        cap.release()
    if not out:
        raise RuntimeError(f"No frames could be read from {path}")
    return out


def background_image(source: str | Path, n_frames: int = 40) -> np.ndarray:
    """Background of a fixed camera: the image itself, or the median of video frames."""
    if is_image(source):
        return read_image(source)
    from topotrack.autocalib import median_background

    return median_background(sample_frames(source, n_frames))
