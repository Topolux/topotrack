"""Object detection: people (players, goalkeepers, referees) and the ball.

The default detector is RF-DETR with COCO weights. Only the sizes released under the
Apache-2.0 license (nano, small, medium, large) are accepted. RF-DETR is an optional
dependency: ``pip install "topotrack[detect]"``.

Small objects such as the ball are found with tiled inference: the frame is cut into
overlapping tiles, each tile is run through the detector, and the boxes are merged
with non-maximum suppression.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PERSON = 0
BALL = 1
CLASS_NAMES = {PERSON: "person", BALL: "ball"}

# Sizes of RF-DETR released under Apache-2.0. Other sizes use the Platform Model
# License and must not be used.
RFDETR_APACHE_SIZES = {
    "nano": "RFDETRNano",
    "small": "RFDETRSmall",
    "medium": "RFDETRMedium",
    "large": "RFDETRLarge",
}
COCO_PERSON = "person"
COCO_BALL = "sports ball"


@dataclass
class Detections:
    """Boxes in pixel coordinates ``(x0, y0, x1, y1)`` with scores and class ids."""

    boxes: np.ndarray
    scores: np.ndarray
    classes: np.ndarray

    @staticmethod
    def empty() -> Detections:
        return Detections(np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int))

    def __len__(self) -> int:
        return len(self.scores)

    def select(self, mask: np.ndarray) -> Detections:
        return Detections(self.boxes[mask], self.scores[mask], self.classes[mask])

    def of_class(self, cls: int) -> Detections:
        return self.select(self.classes == cls)

    @staticmethod
    def concat(items: list[Detections]) -> Detections:
        items = [d for d in items if len(d)]
        if not items:
            return Detections.empty()
        return Detections(
            np.concatenate([d.boxes for d in items]),
            np.concatenate([d.scores for d in items]),
            np.concatenate([d.classes for d in items]),
        )


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between boxes ``a`` (N, 4) and ``b`` (M, 4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.5) -> np.ndarray:
    """Indices kept by greedy non-maximum suppression, best score first."""
    order = np.argsort(-scores)
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        ious = box_iou(boxes[i : i + 1], boxes[order[1:]])[0]
        order = order[1:][ious < iou_threshold]
    return np.array(keep, dtype=int)


def merge_detections(dets: Detections, iou_threshold: float = 0.5) -> Detections:
    """Class-wise non-maximum suppression."""
    parts = []
    for cls in np.unique(dets.classes):
        d = dets.of_class(cls)
        parts.append(d.select(nms(d.boxes, d.scores, iou_threshold)))
    return Detections.concat(parts)


def tile_grid(
    width: int, height: int, tile: int, overlap: float
) -> list[tuple[int, int, int, int]]:
    """Tiles ``(x0, y0, x1, y1)`` covering the image with the given overlap."""
    if tile >= width and tile >= height:
        return [(0, 0, width, height)]
    stride = max(1, int(round(tile * (1.0 - overlap))))

    def starts(n: int) -> list[int]:
        if n <= tile:
            return [0]
        s = list(range(0, n - tile, stride))
        s.append(n - tile)
        return sorted(set(s))

    return [
        (x, y, min(x + tile, width), min(y + tile, height))
        for y in starts(height)
        for x in starts(width)
    ]


RawDetector = Callable[[np.ndarray], Detections]


class TiledDetector:
    """Run a detector on the full frame and on overlapping tiles, then merge.

    Boxes cut by a tile border (touching an inner tile edge) are dropped from that tile,
    since a neighboring tile or the full frame sees them whole.
    """

    def __init__(
        self,
        detector: RawDetector,
        tile: int = 640,
        overlap: float = 0.2,
        full_frame: bool = True,
        tile_classes: tuple[int, ...] | None = None,
        iou_threshold: float = 0.5,
    ) -> None:
        self.detector = detector
        self.tile = tile
        self.overlap = overlap
        self.full_frame = full_frame
        self.tile_classes = tile_classes
        self.iou_threshold = iou_threshold

    def __call__(self, frame: np.ndarray) -> Detections:
        h, w = frame.shape[:2]
        parts = [self.detector(frame)] if self.full_frame else []
        tiles = tile_grid(w, h, self.tile, self.overlap)
        if len(tiles) > 1 or not self.full_frame:
            for x0, y0, x1, y1 in tiles:
                d = self.detector(np.ascontiguousarray(frame[y0:y1, x0:x1]))
                if not len(d):
                    continue
                b = d.boxes + np.array([x0, y0, x0, y0], dtype=float)
                margin = 2.0
                cut = (
                    ((b[:, 0] <= x0 + margin) & (x0 > 0))
                    | ((b[:, 1] <= y0 + margin) & (y0 > 0))
                    | ((b[:, 2] >= x1 - margin) & (x1 < w))
                    | ((b[:, 3] >= y1 - margin) & (y1 < h))
                )
                keep = ~cut
                if self.tile_classes is not None:
                    keep &= np.isin(d.classes, self.tile_classes)
                parts.append(Detections(b[keep], d.scores[keep], d.classes[keep]))
        return merge_detections(Detections.concat(parts), self.iou_threshold)


class RFDETRDetector:
    """RF-DETR COCO detector reduced to the person and ball classes."""

    def __init__(
        self,
        size: str = "medium",
        threshold: float = 0.3,
        ball_threshold: float = 0.15,
        device: str | None = None,
        weights: str | None = None,
    ) -> None:
        size = size.lower()
        if size not in RFDETR_APACHE_SIZES:
            raise ValueError(
                f"RF-DETR size {size!r} is not allowed. Only the Apache-2.0 sizes "
                f"{sorted(RFDETR_APACHE_SIZES)} can be used."
            )
        try:
            import rfdetr
        except ImportError as exc:  # pragma: no cover - depends on the install
            raise ImportError(
                'RF-DETR is not installed. Install it with: pip install "topotrack[detect]"'
            ) from exc
        cls = getattr(rfdetr, RFDETR_APACHE_SIZES[size])
        kwargs = {}
        if device:
            kwargs["device"] = device
        if weights:
            kwargs["pretrain_weights"] = weights
        self.model = cls(**kwargs)
        lic = getattr(getattr(self.model, "model_config", None), "license", None)
        if lic is not None and lic != "Apache-2.0":
            raise ValueError(f"RF-DETR {size} reports license {lic!r}; only Apache-2.0 is allowed")
        self.threshold = threshold
        self.ball_threshold = ball_threshold
        from rfdetr.assets.coco_classes import COCO_CLASSES

        self.person_id = next(k for k, v in COCO_CLASSES.items() if v == COCO_PERSON)
        self.ball_id = next(k for k, v in COCO_CLASSES.items() if v == COCO_BALL)

    def __call__(self, frame: np.ndarray) -> Detections:
        rgb = np.ascontiguousarray(frame[:, :, ::-1])  # OpenCV BGR to RGB
        d = self.model.predict(rgb, threshold=min(self.threshold, self.ball_threshold))
        return convert_coco(
            np.asarray(d.xyxy, float),
            np.asarray(d.confidence, float),
            np.asarray(d.class_id, int),
            self.person_id,
            self.ball_id,
            self.threshold,
            self.ball_threshold,
        )


def convert_coco(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    person_id: int,
    ball_id: int,
    threshold: float,
    ball_threshold: float,
) -> Detections:
    """Keep COCO person and ball boxes above their thresholds and relabel them."""
    person = (class_ids == person_id) & (scores >= threshold)
    ball = (class_ids == ball_id) & (scores >= ball_threshold)
    keep = person | ball
    classes = np.where(class_ids[keep] == ball_id, BALL, PERSON)
    return Detections(boxes[keep].reshape(-1, 4), scores[keep], classes.astype(int))


def build_detector(
    name: str = "rfdetr-medium",
    device: str | None = None,
    tiles: bool = True,
    tile_size: int = 640,
    threshold: float = 0.3,
) -> RawDetector:
    """Detector from a name like ``rfdetr-medium``; tiled for the ball if ``tiles``."""
    family, _, size = name.partition("-")
    if family != "rfdetr":
        raise ValueError(f"Unknown detector {name!r}; use rfdetr-nano/small/medium/large")
    base = RFDETRDetector(size or "medium", threshold=threshold, device=device)
    if tiles:
        return TiledDetector(base, tile=tile_size, overlap=0.2)
    return base


# --------------------------------------------------------------------------- files
def save_detections(path: str | Path, frames: list[int], dets: list[Detections]) -> None:
    """Write detections of many frames to Parquet or CSV (by file suffix)."""
    import pyarrow as pa

    rows = {k: [] for k in ("frame", "x0", "y0", "x1", "y1", "score", "cls")}
    for f, d in zip(frames, dets):
        for b, s, c in zip(d.boxes, d.scores, d.classes):
            rows["frame"].append(int(f))
            for k, v in zip(("x0", "y0", "x1", "y1"), b):
                rows[k].append(float(v))
            rows["score"].append(float(s))
            rows["cls"].append(int(c))
    table = pa.table(rows)
    _write_table(table, path)


def load_detections(path: str | Path) -> dict[int, Detections]:
    table = _read_table(path)
    cols = {
        k: np.asarray(table.column(k).to_numpy(zero_copy_only=False)) for k in table.column_names
    }
    out: dict[int, Detections] = {}
    if len(cols.get("frame", [])) == 0:
        return out
    order = np.argsort(cols["frame"], kind="stable")
    frames = cols["frame"][order]
    boxes = np.column_stack([cols[k][order] for k in ("x0", "y0", "x1", "y1")]).astype(float)
    scores = cols["score"][order].astype(float)
    classes = cols["cls"][order].astype(int)
    bounds = np.flatnonzero(np.diff(frames)) + 1
    for idx in np.split(np.arange(len(frames)), bounds):
        out[int(frames[idx[0]])] = Detections(boxes[idx], scores[idx], classes[idx])
    return out


class FileDetector:
    """Detector that returns precomputed detections, keyed by frame index."""

    def __init__(self, path: str | Path) -> None:
        self.by_frame = load_detections(path)

    def for_frame(self, frame_index: int) -> Detections:
        return self.by_frame.get(frame_index, Detections.empty())


def _write_table(table, path: str | Path) -> None:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        import pyarrow.csv as pacsv

        pacsv.write_csv(table, str(path))
    else:
        import pyarrow.parquet as pq

        pq.write_table(table, str(path))


def _read_table(path: str | Path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        import pyarrow.csv as pacsv

        return pacsv.read_csv(str(path))
    import pyarrow.parquet as pq

    return pq.read_table(str(path))
