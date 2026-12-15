"""The whole v1 pipeline: calibration, tracking, metrics, bird's-eye map and report."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import __version__
from .calibration import CalibrationResult, PointObs, calibrate, load_calibration
from .camera import Camera
from .pitch import Pitch


class CalibrationFailed(RuntimeError):
    pass


def calibrate_image(
    image: np.ndarray,
    model: str,
    pitch: Pitch,
    points: list[PointObs] | None = None,
    check_points: list[PointObs] | None = None,
    use_lines: bool = True,
    placement: str = "side",
    distortion: str = "auto",
    free_principal_point: bool = False,
    log: Callable[[str], None] = print,
) -> CalibrationResult:
    """Calibrate from a background image, automatically or from marked points.

    With marked points and lines, the points start the fit and the lines refine it. If
    the lines cannot be fitted but there are at least 4 points, the points alone are
    used and a note says so.
    """
    from .autocalib import AutoCalibrationError, auto_calibrate

    points = points or []
    checks = check_points or []
    h, w = image.shape[:2]
    kwargs = dict(
        pitch=pitch,
        distortion=distortion,
        free_principal_point=free_principal_point,
        check_points=checks,
    )
    if points and not use_lines:
        return calibrate(model, (w, h), points, **kwargs)
    try:
        return auto_calibrate(image, model, placement=placement, points=points, **kwargs)
    except AutoCalibrationError as exc:
        if len(points) >= 4:
            log(f"Line refinement failed ({exc}); using the marked points only.")
            result = calibrate(model, (w, h), points, **kwargs)
            result.notes.append("line refinement failed; points only")
            return result
        raise CalibrationFailed(str(exc)) from exc


@dataclass
class RunOutputs:
    out_dir: Path
    files: dict[str, Path] = field(default_factory=dict)
    report: dict = field(default_factory=dict)


def run_pipeline(
    source: str | Path,
    out_dir: str | Path,
    detector,
    model: str | None = None,
    calibration: str | Path | None = None,
    pitch: Pitch | None = None,
    points: list[PointObs] | None = None,
    placement: str = "side",
    start: int = 0,
    stop: int | None = None,
    step: int = 1,
    fps: float | None = None,
    birdseye: bool = True,
    heatmaps: bool = True,
    csv: bool = False,
    log: Callable[[str], None] = print,
    progress: Callable[[int], None] | None = None,
) -> RunOutputs:
    """Run everything on one video and write the outputs into ``out_dir``.

    ``detector`` is a callable detector or a :class:`~topotrack.detect.FileDetector`.
    Either ``calibration`` (an existing calibration.json) or ``model`` must be given.
    """
    import cv2

    from .birdseye import heatmap_image, team_colors_bgr, write_birdseye_video
    from .draw import draw_pitch_overlay
    from .io import background_image, iter_frames, video_info
    from .metrics import ball_stats, stats_to_dicts, team_stats, track_stats
    from .tracking import KIND_PERSON, track_frames

    out = RunOutputs(Path(out_dir))
    out.out_dir.mkdir(parents=True, exist_ok=True)
    info = video_info(source)
    fps = fps or info.fps or 25.0

    # 1. Calibration
    calib_path = out.out_dir / "calibration.json"
    if calibration is not None:
        camera, pitch_c, calib = load_calibration(calibration)
        pitch = pitch or pitch_c
        calib_path.write_text(json.dumps(calib, indent=2), encoding="utf-8")
        log(f"Using calibration {calibration}")
    else:
        if model is None:
            raise ValueError("Give a camera model or an existing calibration")
        pitch = pitch or Pitch()
        log("Building the background image")
        background = background_image(source)
        log(f"Calibrating the {model} camera")
        result = calibrate_image(background, model, pitch, points, placement=placement, log=log)
        result.save(calib_path)
        camera = result.camera
        calib = result.to_dict()
        overlay = out.out_dir / "calibration_overlay.jpg"
        cv2.imwrite(str(overlay), draw_pitch_overlay(background, camera, pitch))
        out.files["calibration_overlay"] = overlay
        q = calib["quality"]
        log(f"Calibration: {result.method}, RMS {q['rms_px']:.2f} px")
    out.files["calibration"] = calib_path
    _check_size(camera, info.size)

    # 2. Tracking
    log("Detecting and tracking")
    stop = stop if stop is not None else (info.frame_count or None)
    seen = []

    def counted():
        for index, frame in iter_frames(source, start, stop, step):
            seen.append(index)
            yield index, frame

    result = track_frames(counted(), camera, detector, fps, pitch, progress=progress)
    n_frames = len(seen)
    tracks_path = out.out_dir / "tracks.parquet"
    result.save(tracks_path)
    out.files["tracks"] = tracks_path
    if csv:
        result.save(out.out_dir / "tracks.csv")
        out.files["tracks_csv"] = out.out_dir / "tracks.csv"

    # 3. Metrics and report
    stats = track_stats(result)
    teams_bgr = team_colors_bgr(result.team_model)
    report = {
        "topotrack_version": __version__,
        "video": {
            "file": Path(source).name,
            "width": info.width,
            "height": info.height,
            "fps": fps,
            "frames_processed": n_frames,
            "start_frame": start,
            "step": step,
        },
        "pitch": pitch.to_dict(),
        "calibration": {
            "model": calib["camera"]["model"],
            "method": calib.get("method"),
            "quality": {
                k: calib.get("quality", {}).get(k)
                for k in ("rms_px", "line_rms_px", "point_rms_px", "check_rmse_m")
            },
        },
        "teams": [
            {**t, "color_bgr": list(teams_bgr[t["team"]])} for t in team_stats(result, stats)
        ],
        "tracks": stats_to_dicts(stats),
        "ball": ball_stats(result, n_frames),
        "notes": [
            "One person can have several tracks when they are lost for a while.",
            "The ball position on the pitch is its ground projection; it is only right "
            "while the ball is on the ground.",
            "Distances use the smoothed positions; speeds above 12 m/s are clipped.",
        ],
    }
    report_path = out.out_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out.files["report"] = report_path
    out.report = report

    # 4. Bird's-eye video and heatmaps
    if birdseye and seen:
        path = out.out_dir / "birdseye.mp4"
        log("Writing the bird's-eye video")
        write_birdseye_video(result, pitch, path, np.array(seen), fps=fps / step)
        out.files["birdseye"] = path
    if heatmaps and len(result):
        kind, team, role = result.column("kind"), result.column("team"), result.column("role")
        for t in (0, 1):
            sel = (kind == KIND_PERSON) & (team == t) & (role == "player")
            if not sel.any():
                continue
            xy = np.column_stack([result.column("x")[sel], result.column("y")[sel]])
            path = out.out_dir / f"heatmap_team{t}.png"
            cv2.imwrite(str(path), heatmap_image(xy, pitch))
            out.files[f"heatmap_team{t}"] = path
    return out


def _check_size(camera: Camera, size: tuple[int, int]) -> None:
    if tuple(camera.image_size) != tuple(size):
        w, h = camera.image_size
        raise ValueError(f"The calibration is for {w}x{h} but the video is {size[0]}x{size[1]}.")
