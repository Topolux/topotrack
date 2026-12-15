"""Evaluation against ground truth: tracking in the image and positions on the pitch.

Two kinds of ground truth are read:

- MOTChallenge-style ``gt.txt`` (image boxes), as used by the SoccerTrack v2 MOT task:
  ``frame, track_id, x, y, w, h, conf, class, visibility`` with 1-based frames.
- Game state records on the pitch, as a JSON array of objects (SoccerTrack v2 GSR task)
  or a CSV with the same fields: a frame (``frame`` or ``image_id``), an id
  (``track_id`` or ``player_id``), ``x`` and ``y`` in metres, and optionally ``role``
  and ``team_side``.

Metrics, all implemented here without outside packages:

- HOTA with its parts DetA, AssA and LocA, averaged over the thresholds 0.05 ... 0.95
  (the definition of Luiten et al., 2021, as in TrackEval). In the image the
  similarity is box IoU; on the pitch it is ``exp(ln(0.05) d^2 / tau^2)`` for a
  distance ``d``, which is 0.05 at ``d = tau`` (5 m by default).
- CLEAR MOT (MOTA, ID switches) and IDF1, with a match threshold of IoU 0.5 in the
  image and 2 m on the pitch.
- On the pitch also: position error of matched pairs (RMSE, median, 95th percentile)
  and team accuracy.

The pitch axes of a ground truth file may differ from Topotrack's (origin at the
center spot, x along the length). ``align_pitch_frames`` finds the mirror and offset
that fit best and reports it.
"""

from __future__ import annotations

import csv
import itertools
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .detect import box_iou

ALPHAS = np.arange(0.05, 0.99, 0.05)
EPS = np.finfo(float).eps


# --------------------------------------------------------------------------- data
@dataclass
class Sequence:
    """Objects per frame: ids (N,), values (N, D) and optional labels."""

    frames: np.ndarray  # (N,)
    ids: np.ndarray  # (N,)
    values: np.ndarray  # (N, D): boxes x0,y0,x1,y1 or pitch x,y
    team: np.ndarray | None = None  # (N,) labels, any type
    role: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.frames)

    def select(self, mask: np.ndarray) -> Sequence:
        return Sequence(
            self.frames[mask],
            self.ids[mask],
            self.values[mask],
            None if self.team is None else self.team[mask],
            None if self.role is None else self.role[mask],
        )

    def by_frame(self) -> dict[int, np.ndarray]:
        order = np.argsort(self.frames, kind="stable")
        f = self.frames[order]
        out = {}
        if len(f) == 0:
            return out
        bounds = np.flatnonzero(np.diff(f)) + 1
        for idx in np.split(order, bounds):
            out[int(self.frames[idx[0]])] = idx
        return out


def load_mot(path: str | Path, frame_offset: int = -1, person_only: bool = True) -> Sequence:
    """Read a MOTChallenge ``gt.txt``/result file; boxes become ``x0, y0, x1, y1``.

    ``frame_offset`` is added to the file's frame numbers; the default -1 turns the
    1-based MOT frames into Topotrack's 0-based video frame indices.
    """
    rows = []
    with open(path, newline="") as fh:
        for rec in csv.reader(fh):
            if not rec or rec[0].strip().startswith("#"):
                continue
            try:
                vals = [float(v) for v in rec[:9]]
            except ValueError:
                continue  # header line
            rows.append(vals + [1.0] * (9 - len(vals)))
    a = np.array(rows, float).reshape(-1, 9)
    if person_only and len(a):
        cls = a[:, 7]
        # Ground truth marks people with class 1 and ignored boxes with -1; tracker
        # result files usually have -1 in every class column.
        keep = a[:, 6] != 0 if np.all(cls == -1) else cls == 1
        a = a[keep]
    boxes = np.column_stack([a[:, 2], a[:, 3], a[:, 2] + a[:, 4], a[:, 3] + a[:, 5]])
    return Sequence(a[:, 0].astype(int) + frame_offset, a[:, 1].astype(int), boxes)


def save_mot(path: str | Path, seq: Sequence, frame_offset: int = 1) -> None:
    """Write boxes in MOTChallenge format (1-based frames by default)."""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        for f, i, b in zip(seq.frames, seq.ids, seq.values):
            w.writerow(
                [int(f) + frame_offset, int(i), f"{b[0]:.2f}", f"{b[1]:.2f}",
                 f"{b[2] - b[0]:.2f}", f"{b[3] - b[1]:.2f}", 1, 1, 1]
            )  # fmt: skip


def _pick(rec: dict, *keys):
    for k in keys:
        if k in rec and rec[k] is not None:
            return rec[k]
    return None


def load_pitch_records(path: str | Path, frame_offset: int = 0) -> Sequence:
    """Read game state records (JSON array, or CSV with a header) as pitch positions."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with open(path, newline="") as fh:
            records = list(csv.DictReader(fh))
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        records = data if isinstance(data, list) else data.get("records", data.get("data", []))
    frames, ids, xy, team, role = [], [], [], [], []
    id_map: dict = {}
    for r in records:
        f = _pick(r, "frame", "image_id")
        pid = _pick(r, "track_id", "player_id", "id")
        x, y = _pick(r, "x"), _pick(r, "y")
        if f is None or pid is None or x in (None, "") or y in (None, ""):
            continue
        frames.append(int(float(f)) + frame_offset)
        ids.append(id_map.setdefault(str(pid), len(id_map) + 1))
        xy.append((float(x), float(y)))
        team.append(_pick(r, "team_side", "team"))
        role.append(_pick(r, "role"))
    return Sequence(
        np.array(frames, int),
        np.array(ids, int),
        np.array(xy, float).reshape(-1, 2),
        np.array(team, dtype=object),
        np.array(role, dtype=object),
    )


def sequences_from_tracks(result, frames: np.ndarray | None = None) -> tuple[Sequence, Sequence]:
    """Image boxes and pitch positions of the people in a tracks table.

    Rows without a detection (bridged gaps) have no box and are left out of the image
    sequence; on the pitch they are kept.
    """
    from .tracking import KIND_PERSON

    kind = result.column("kind")
    sel = kind == KIND_PERSON
    if frames is not None:
        sel &= np.isin(result.column("frame"), frames)
    f = result.column("frame")[sel].astype(int)
    tid = result.column("track_id")[sel].astype(int)
    boxes = np.column_stack([result.column(c)[sel] for c in ("x0", "y0", "x1", "y1")])
    xy = np.column_stack([result.column("x")[sel], result.column("y")[sel]])
    team = result.column("team")[sel]
    role = result.column("role")[sel]
    has_box = np.isfinite(boxes).all(axis=1)
    image = Sequence(f[has_box], tid[has_box], boxes[has_box], team[has_box], role[has_box])
    pitch = Sequence(f, tid, xy, team, role)
    return image, pitch


# --------------------------------------------------------------------------- similarity
def iou_similarity(gt: np.ndarray, pr: np.ndarray) -> np.ndarray:
    return box_iou(gt, pr)


def distance_similarity(tau: float = 5.0) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Similarity 1 at zero distance, 0.05 at ``tau`` metres, Gaussian in between."""

    def sim(gt: np.ndarray, pr: np.ndarray) -> np.ndarray:
        d2 = np.sum((gt[:, None, :] - pr[None, :, :]) ** 2, axis=2)
        return np.exp(np.log(0.05) * d2 / tau**2)

    return sim


# --------------------------------------------------------------------------- HOTA
def _frames(gt: Sequence, pr: Sequence, frames=None):
    g, p = gt.by_frame(), pr.by_frame()
    keys = sorted(set(g) | set(p)) if frames is None else sorted(frames)
    empty = np.zeros(0, int)
    for f in keys:
        yield f, g.get(f, empty), p.get(f, empty)


def _dense_ids(ids: np.ndarray) -> tuple[np.ndarray, int]:
    uniq, inv = np.unique(ids, return_inverse=True)
    return inv, len(uniq)


def hota(gt: Sequence, pr: Sequence, similarity, frames=None) -> dict:
    """HOTA, DetA, AssA and LocA (means over the thresholds ``ALPHAS``)."""
    gid, ng = _dense_ids(gt.ids)
    pid, npr = _dense_ids(pr.ids)
    sims = []
    potential = np.zeros((ng, npr))
    g_count = np.zeros(ng)
    p_count = np.zeros(npr)
    for _, gi, pi in _frames(gt, pr, frames):
        s = similarity(gt.values[gi], pr.values[pi]) if len(gi) and len(pi) else None
        sims.append((gi, pi, s))
        if s is not None:
            denom = s.sum(0)[None, :] + s.sum(1)[:, None] - s
            s_iou = np.where(denom > EPS, s / np.maximum(denom, EPS), 0)
            potential[gid[gi][:, None], pid[pi][None, :]] += s_iou
        g_count[gid[gi]] += 1
        p_count[pid[pi]] += 1
    gas = potential / np.maximum(g_count[:, None] + p_count[None, :] - potential, EPS)

    na = len(ALPHAS)
    tp, fn, fp, loc = np.zeros(na), np.zeros(na), np.zeros(na), np.zeros(na)
    matches = [np.zeros((ng, npr)) for _ in ALPHAS]
    for gi, pi, s in sims:
        if s is None:
            fn += len(gi)
            fp += len(pi)
            continue
        score = gas[gid[gi][:, None], pid[pi][None, :]] * s
        rows, cols = linear_sum_assignment(-score)
        for a, alpha in enumerate(ALPHAS):
            ok = s[rows, cols] >= alpha - EPS
            r, c = rows[ok], cols[ok]
            n = len(r)
            tp[a] += n
            fn[a] += len(gi) - n
            fp[a] += len(pi) - n
            if n:
                loc[a] += s[r, c].sum()
                matches[a][gid[gi][r], pid[pi][c]] += 1
    ass = np.zeros(na)
    for a in range(na):
        m = matches[a]
        ass_m = m / np.maximum(1, g_count[:, None] + p_count[None, :] - m)
        ass[a] = np.sum(m * ass_m) / max(1.0, tp[a])
    det = tp / np.maximum(1.0, tp + fn + fp)
    h = np.sqrt(det * ass)
    loca = np.maximum(EPS, loc) / np.maximum(EPS, tp)
    return {
        "HOTA": float(h.mean()),
        "DetA": float(det.mean()),
        "AssA": float(ass.mean()),
        "LocA": float(loca.mean()),
        "HOTA(0)": float(h[0]),
    }


# --------------------------------------------------------------------------- CLEAR, IDF1
def _frame_matches(gt, pr, similarity, threshold, frames=None):
    """Per-frame one-to-one matches with similarity >= threshold."""
    out = []
    for f, gi, pi in _frames(gt, pr, frames):
        if len(gi) and len(pi):
            s = similarity(gt.values[gi], pr.values[pi])
            cost = np.where(s >= threshold, -s, 1e6)
            r, c = linear_sum_assignment(cost)
            ok = s[r, c] >= threshold
            out.append((f, gi, pi, gi[r[ok]], pi[c[ok]]))
        else:
            out.append((f, gi, pi, np.zeros(0, int), np.zeros(0, int)))
    return out


def clear_mot(gt: Sequence, pr: Sequence, similarity, threshold: float, frames=None) -> dict:
    """MOTA, MOTP-like mean similarity, ID switches, IDF1, precision and recall.

    For MOTA, a ground truth object keeps its last matched track when it is still a
    valid match, as in the CLEAR MOT definition.
    """
    n_gt = n_pr = tp = idsw = 0
    sim_sum = 0.0
    last: dict[int, int] = {}
    pairs = {}  # (gt id, pr id) -> frames matched, for IDF1
    for _, gi, pi in _frames(gt, pr, frames):
        n_gt += len(gi)
        n_pr += len(pi)
        if not (len(gi) and len(pi)):
            continue
        s = similarity(gt.values[gi], pr.values[pi])
        valid = s >= threshold
        cost = np.where(valid, -s, 1e6)
        # Keep previous assignments where they are still valid.
        g_ids, p_ids = gt.ids[gi], pr.ids[pi]
        for a, g in enumerate(g_ids):
            if g in last:
                b = np.flatnonzero(p_ids == last[g])
                if len(b) and valid[a, b[0]]:
                    cost[a, b[0]] = -1e3
        r, c = linear_sum_assignment(cost)
        ok = valid[r, c]
        r, c = r[ok], c[ok]
        tp += len(r)
        sim_sum += float(s[r, c].sum())
        for a, b in zip(r, c):
            g, p = int(g_ids[a]), int(p_ids[b])
            if g in last and last[g] != p:
                idsw += 1
            last[g] = p
        # IDF1 counts every frame-level pair that could be matched.
        for a, b in zip(*np.nonzero(valid)):
            key = (int(g_ids[a]), int(p_ids[b]))
            pairs[key] = pairs.get(key, 0) + 1
    fn, fp = n_gt - tp, n_pr - tp
    mota = 1 - (fn + fp + idsw) / max(1, n_gt)
    idtp = _idf1_tp(gt, pr, pairs)
    idf1 = 2 * idtp / max(1, n_gt + n_pr)
    return {
        "MOTA": float(mota),
        "IDF1": float(idf1),
        "IDSW": int(idsw),
        "precision": tp / max(1, n_pr),
        "recall": tp / max(1, n_gt),
        "mean_similarity": sim_sum / max(1, tp),
        "gt_objects": int(n_gt),
        "predicted_objects": int(n_pr),
    }


def _idf1_tp(gt: Sequence, pr: Sequence, pairs: dict) -> int:
    """Identity true positives from the best one-to-one id mapping."""
    if not pairs:
        return 0
    g_ids = sorted({g for g, _ in pairs})
    p_ids = sorted({p for _, p in pairs})
    gi = {g: i for i, g in enumerate(g_ids)}
    pj = {p: j for j, p in enumerate(p_ids)}
    m = np.zeros((len(g_ids), len(p_ids)))
    for (g, p), n in pairs.items():
        m[gi[g], pj[p]] = n
    r, c = linear_sum_assignment(-m)
    return int(m[r, c].sum())


# --------------------------------------------------------------------------- pitch
def align_pitch_frames(
    gt: Sequence, pr: Sequence, length: float = 105.0, width: float = 68.0
) -> tuple[np.ndarray, str]:
    """Bring ground truth positions into Topotrack's pitch axes.

    Tries the four mirror images, each with the origin at the center or at a corner,
    and keeps the one whose matched positions are closest. Returns the converted
    positions and a description of the transform.
    """
    best = (np.inf, gt.values, "identity")
    g, p = gt.by_frame(), pr.by_frame()
    common = sorted(set(g) & set(p))
    common = common[:: max(1, len(common) // 200)]
    for origin in ("center", "corner"):
        base = gt.values - (np.array([length / 2, width / 2]) if origin == "corner" else 0)
        for sx in (1, -1):
            for sy in (1, -1):
                v = base * np.array([sx, sy])
                cost = []
                for f in common:
                    d = np.linalg.norm(v[g[f]][:, None] - pr.values[p[f]][None], axis=2)
                    r, c = linear_sum_assignment(d)
                    cost.extend(np.minimum(d[r, c], 10.0))
                score = float(np.mean(cost)) if cost else np.inf
                if score < best[0]:
                    name = f"origin={origin}, x*{sx}, y*{sy}"
                    best = (score, v, name)
    return best[1], best[2]


def pitch_errors(gt: Sequence, pr: Sequence, max_distance: float = 2.0, frames=None) -> dict:
    """Position errors of matched people (one-to-one within ``max_distance``)."""
    errs = []
    for _, gi, pi in _frames(gt, pr, frames):
        if not (len(gi) and len(pi)):
            continue
        d = np.linalg.norm(gt.values[gi][:, None] - pr.values[pi][None], axis=2)
        r, c = linear_sum_assignment(np.where(d <= max_distance, d, 1e6))
        ok = d[r, c] <= max_distance
        errs.extend(d[r[ok], c[ok]])
    e = np.array(errs)
    if len(e) == 0:
        return {"matched": 0}
    return {
        "matched": int(len(e)),
        "rmse_m": float(np.sqrt(np.mean(e**2))),
        "median_m": float(np.median(e)),
        "p95_m": float(np.percentile(e, 95)),
    }


def team_accuracy(gt: Sequence, pr: Sequence, max_distance: float = 2.0, frames=None) -> dict:
    """Share of matched people whose team is right, under the best team label mapping."""
    if gt.team is None or pr.team is None:
        return {}
    counts: dict[tuple, int] = {}
    for _, gi, pi in _frames(gt, pr, frames):
        if not (len(gi) and len(pi)):
            continue
        d = np.linalg.norm(gt.values[gi][:, None] - pr.values[pi][None], axis=2)
        r, c = linear_sum_assignment(np.where(d <= max_distance, d, 1e6))
        for a, b in zip(r, c):
            if d[a, b] > max_distance:
                continue
            gtl, prl = gt.team[gi[a]], pr.team[pi[b]]
            if gtl in (None, "", "null") or prl in (-1, None):
                continue
            counts[(str(gtl), int(prl))] = counts.get((str(gtl), int(prl)), 0) + 1
    labels = sorted({g for g, _ in counts})
    if len(labels) == 0:
        return {}
    best, best_map = -1, None
    for perm in itertools.permutations([0, 1], min(2, len(labels))):
        mapping = dict(zip(labels[:2], perm))
        right = sum(n for (g, p), n in counts.items() if mapping.get(g) == p)
        if right > best:
            best, best_map = right, mapping
    total = sum(counts.values())
    return {"team_accuracy": best / max(1, total), "pairs": total, "mapping": best_map}


# --------------------------------------------------------------------------- top level
def evaluate_image(gt: Sequence, pr: Sequence, frames=None) -> dict:
    out = hota(gt, pr, iou_similarity, frames)
    out.update(clear_mot(gt, pr, iou_similarity, 0.5, frames))
    return out


def evaluate_pitch(
    gt: Sequence, pr: Sequence, tau: float = 5.0, match_m: float = 2.0, frames=None
) -> dict:
    sim = distance_similarity(tau)
    out = hota(gt, pr, sim, frames)
    out.update(clear_mot(gt, pr, sim, float(np.exp(np.log(0.05) * match_m**2 / tau**2)), frames))
    out.update(pitch_errors(gt, pr, match_m, frames))
    out.update(team_accuracy(gt, pr, match_m, frames))
    return out
