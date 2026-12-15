import cv2
import numpy as np
import pytest

from topotrack.detect import (
    BALL,
    PERSON,
    Detections,
    FileDetector,
    RFDETRDetector,
    TiledDetector,
    box_iou,
    convert_coco,
    load_detections,
    merge_detections,
    nms,
    save_detections,
    tile_grid,
)


def test_box_iou():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
    np.testing.assert_allclose(box_iou(a, b)[0], [1.0, 50 / 150, 0.0])
    assert box_iou(a, np.zeros((0, 4))).shape == (1, 0)


def test_nms_keeps_best_of_overlapping_boxes():
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]], float)
    scores = np.array([0.6, 0.9, 0.5])
    assert sorted(nms(boxes, scores, 0.5).tolist()) == [1, 2]


def test_merge_is_class_wise():
    d = Detections(
        np.array([[0, 0, 10, 10], [0, 0, 10, 10]], float),
        np.array([0.9, 0.8]),
        np.array([PERSON, BALL]),
    )
    assert len(merge_detections(d)) == 2


@pytest.mark.parametrize("size", [(1920, 1080), (3840, 1080), (500, 400)])
def test_tile_grid_covers_image(size):
    w, h = size
    tiles = tile_grid(w, h, 640, 0.2)
    covered = np.zeros((h, w), bool)
    for x0, y0, x1, y1 in tiles:
        assert x1 - x0 <= 640 and y1 - y0 <= 640
        covered[y0:y1, x0:x1] = True
    assert covered.all()


def test_convert_coco_relabels_and_thresholds():
    boxes = np.arange(16, dtype=float).reshape(4, 4)
    d = convert_coco(
        boxes, np.array([0.9, 0.2, 0.2, 0.9]), np.array([1, 1, 37, 3]), 1, 37, 0.3, 0.15
    )
    assert d.classes.tolist() == [PERSON, BALL]
    np.testing.assert_allclose(d.boxes, boxes[[0, 2]])


def test_rfdetr_rejects_non_apache_sizes():
    with pytest.raises(ValueError, match="Apache"):
        RFDETRDetector("xlarge")
    with pytest.raises(ValueError, match="Apache"):
        RFDETRDetector("2xlarge")


class _BlobDetector:
    """Finds white blobs; like a real detector it works at a fixed input width,
    so tiny objects in a large frame are lost unless the frame is tiled."""

    def __init__(self, input_width=640):
        self.input_width = input_width

    def __call__(self, frame):
        h, w = frame.shape[:2]
        s = min(1.0, self.input_width / w)
        small = cv2.resize(
            frame, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA
        )
        mask = (small.min(axis=2) > 200).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        boxes = []
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area >= 4:
                boxes.append([x / s, y / s, (x + bw) / s, (y + bh) / s])
        boxes = np.array(boxes, float).reshape(-1, 4)
        return Detections(boxes, np.full(len(boxes), 0.9), np.full(len(boxes), BALL))


def test_tiling_finds_small_objects():
    img = np.zeros((1080, 1920, 3), np.uint8)
    centers = [(100, 100), (960, 540), (1900, 1000), (640, 520)]  # last one on a tile seam
    for cx, cy in centers:
        cv2.circle(img, (cx, cy), 3, (255, 255, 255), -1)
    det = _BlobDetector()
    assert len(det(img)) < len(centers)
    tiled = TiledDetector(det, tile=640, overlap=0.2)
    found = tiled(img)
    assert len(found) == len(centers)
    c = (found.boxes[:, :2] + found.boxes[:, 2:]) / 2
    for cx, cy in centers:
        assert np.min(np.hypot(c[:, 0] - cx, c[:, 1] - cy)) < 3


@pytest.mark.parametrize("suffix", [".parquet", ".csv"])
def test_detections_file_roundtrip(tmp_path, suffix):
    d1 = Detections(np.array([[1, 2, 3, 4.5]]), np.array([0.7]), np.array([PERSON]))
    d2 = Detections(
        np.array([[5, 6, 7, 8], [9, 9, 10, 10]], float),
        np.array([0.5, 0.3]),
        np.array([PERSON, BALL]),
    )
    path = tmp_path / f"dets{suffix}"
    save_detections(path, [3, 7, 9], [d1, d2, Detections.empty()])
    loaded = load_detections(path)
    assert sorted(loaded) == [3, 7]
    np.testing.assert_allclose(loaded[7].boxes, d2.boxes)
    assert loaded[7].classes.tolist() == [PERSON, BALL]
    fd = FileDetector(path)
    assert len(fd.for_frame(3)) == 1 and len(fd.for_frame(4)) == 0
