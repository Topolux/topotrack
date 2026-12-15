"""Command line interface for Topotrack."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from topotrack import __version__


def _add_pitch_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--length", type=float, default=105.0, help="pitch length in meters (105)")
    p.add_argument("--width", type=float, default=68.0, help="pitch width in meters (68)")


def _add_detector_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--detector",
        default="rfdetr-medium",
        choices=["rfdetr-nano", "rfdetr-small", "rfdetr-medium", "rfdetr-large"],
        help="RF-DETR size; only the Apache-2.0 sizes are offered (rfdetr-medium)",
    )
    p.add_argument("--device", help="torch device, for example cpu, cuda or mps")
    p.add_argument("--threshold", type=float, default=0.3, help="person score threshold")
    p.add_argument("--no-tiles", action="store_true", help="no tiling (faster, misses the ball)")
    p.add_argument("--tile-size", type=int, default=640)


def _add_range_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--start", type=int, default=0, help="first frame")
    p.add_argument("--stop", type=int, help="stop before this frame")
    p.add_argument("--step", type=int, default=1, help="use every n-th frame")


def _pitch(args):
    from topotrack.pitch import Pitch

    return Pitch(args.length, args.width)


def _read_points(path: str | None, pitch):
    if not path:
        return []
    from topotrack.calibration import points_from_mapping

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    mapping = data.get("points", data) if isinstance(data, dict) else data
    return points_from_mapping(mapping, pitch)


# --------------------------------------------------------------------------- commands
def cmd_keypoints(args) -> int:
    pitch = _pitch(args)
    for i, (name, (x, y)) in enumerate(pitch.keypoints.items()):
        print(f"{i:3d}  {name:<28} x={x:8.3f}  y={y:8.3f}")
    if args.image:
        import cv2

        from topotrack.draw import draw_keypoint_diagram

        cv2.imwrite(args.image, draw_keypoint_diagram(pitch))
        print(f"Diagram written to {args.image}")
    if args.template:
        Path(args.template).write_text(
            json.dumps({"points": {n: [None, None] for n in pitch.keypoints}}, indent=2),
            encoding="utf-8",
        )
        print(f"Point template written to {args.template}; keep the points you can see.")
    return 0


def cmd_background(args) -> int:
    import cv2

    from topotrack.io import background_image

    img = background_image(args.source, args.frames)
    cv2.imwrite(args.output, img)
    print(f"Background written to {args.output} ({img.shape[1]}x{img.shape[0]})")
    return 0


def cmd_calibrate(args) -> int:
    import cv2

    from topotrack.draw import draw_pitch_overlay
    from topotrack.io import background_image
    from topotrack.pipeline import CalibrationFailed, calibrate_image

    pitch = _pitch(args)
    points = [p for p in _read_points(args.points, pitch) if None not in p.uv]
    checks = [p for p in _read_points(args.check_points, pitch) if None not in p.uv]
    image = background_image(args.source, args.frames)
    try:
        result = calibrate_image(
            image,
            args.model,
            pitch,
            points,
            checks,
            use_lines=not args.no_lines,
            placement=args.placement,
            distortion=args.distortion,
            free_principal_point=args.free_principal_point,
        )
    except CalibrationFailed as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    result.save(args.output)
    q = result.to_dict()["quality"]
    print(f"Camera: {result.camera}")
    print(
        f"Method: {result.method}; RMS {q['rms_px']:.2f} px over "
        f"{result.n_points} points and {result.n_line_pixels} line pixels"
    )
    if result.check_rmse_m is not None:
        print(
            f"Check points: RMSE {result.check_rmse_m:.3f} m on the pitch, "
            f"{result.check_rmse_px:.2f} px in the image"
        )
    print(f"Calibration written to {args.output}")
    if args.overlay:
        cv2.imwrite(args.overlay, draw_pitch_overlay(image, result.camera, pitch))
        print(f"Overlay written to {args.overlay}")
    return 0


def _frame_range(args, info):
    stop = args.stop if args.stop is not None else info.frame_count or None
    return args.start, stop, args.step


def _progress(total: int | None, every: int = 250):
    def report(index: int) -> None:
        if index % every == 0:
            msg = f"frame {index}" + (f" / {total}" if total else "")
            print(msg, file=sys.stderr, flush=True)

    return report


def cmd_detect(args) -> int:
    from topotrack.detect import build_detector, save_detections
    from topotrack.io import iter_frames, video_info

    info = video_info(args.source)
    detector = build_detector(
        args.detector,
        device=args.device,
        tiles=not args.no_tiles,
        tile_size=args.tile_size,
        threshold=args.threshold,
    )
    start, stop, step = _frame_range(args, info)
    report = _progress(stop)
    frames, dets = [], []
    for index, frame in iter_frames(args.source, start, stop, step):
        frames.append(index)
        dets.append(detector(frame))
        report(index)
    save_detections(args.output, frames, dets)
    print(f"Detections of {len(frames)} frames written to {args.output}")
    return 0


def cmd_track(args) -> int:
    from topotrack.calibration import load_calibration
    from topotrack.detect import FileDetector, build_detector
    from topotrack.io import iter_frames, video_info
    from topotrack.tracking import track_frames

    camera, pitch, _ = load_calibration(args.calibration)
    info = video_info(args.source)
    if tuple(camera.image_size) != tuple(info.size):
        print(
            f"The calibration is for {camera.image_size[0]}x{camera.image_size[1]} but the "
            f"video is {info.width}x{info.height}.",
            file=sys.stderr,
        )
        return 2
    if args.detections:
        detector = FileDetector(args.detections)
    else:
        detector = build_detector(
            args.detector,
            device=args.device,
            tiles=not args.no_tiles,
            tile_size=args.tile_size,
            threshold=args.threshold,
        )
    fps = args.fps or info.fps or 25.0
    start, stop, step = _frame_range(args, info)
    result = track_frames(
        iter_frames(args.source, start, stop, step),
        camera,
        detector,
        fps,
        pitch,
        progress=_progress(stop),
    )
    result.save(args.output)
    persons = result.column("kind") == "person"
    n_tracks = len(set(result.column("track_id")[persons].tolist()))
    print(f"{n_tracks} person tracks, {len(result)} rows written to {args.output}")
    return 0


def cmd_run(args) -> int:
    from topotrack.detect import FileDetector, build_detector
    from topotrack.io import video_info
    from topotrack.pipeline import CalibrationFailed, run_pipeline

    if not args.calibration and not args.model:
        print("error: give --model to calibrate, or --calibration", file=sys.stderr)
        return 2
    pitch = _pitch(args) if not args.calibration else None
    points = []
    if args.points:
        points = [p for p in _read_points(args.points, pitch or _pitch(args)) if None not in p.uv]
    if args.detections:
        detector = FileDetector(args.detections)
    else:
        detector = build_detector(
            args.detector,
            device=args.device,
            tiles=not args.no_tiles,
            tile_size=args.tile_size,
            threshold=args.threshold,
        )
    info = video_info(args.source)
    stop = args.stop if args.stop is not None else info.frame_count or None
    try:
        out = run_pipeline(
            args.source,
            args.out,
            detector,
            model=args.model,
            calibration=args.calibration,
            pitch=pitch,
            points=points,
            placement=args.placement,
            start=args.start,
            stop=stop,
            step=args.step,
            fps=args.fps,
            birdseye=not args.no_birdseye,
            csv=args.csv,
            progress=_progress(stop),
        )
    except (CalibrationFailed, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for name, path in out.files.items():
        print(f"{name}: {path}")
    return 0


def cmd_evaluate(args) -> int:
    import numpy as np

    from topotrack.evaluate import (
        align_pitch_frames,
        evaluate_image,
        evaluate_pitch,
        load_mot,
        load_pitch_records,
        sequences_from_tracks,
    )
    from topotrack.tracking import load_tracks

    if not args.mot_gt and not args.pitch_gt:
        print("error: give --mot-gt and/or --pitch-gt", file=sys.stderr)
        return 2
    result = load_tracks(args.tracks)
    f = result.column("frame")
    if args.frames:
        a, _, b = args.frames.partition(":")
        frames = np.arange(int(a), int(b))
    elif len(f):
        frames = np.arange(int(f.min()), int(f.max()) + 1, args.step)
    else:
        frames = np.zeros(0, int)
    image, pitch = sequences_from_tracks(result)
    report = {
        "tracks": str(args.tracks),
        "frames": [int(frames[0]), int(frames[-1])] if len(frames) else [],
    }
    if args.mot_gt:
        gt = load_mot(args.mot_gt, frame_offset=args.mot_frame_offset)
        report["image"] = evaluate_image(gt, image, frames)
    if args.pitch_gt:
        gt = load_pitch_records(args.pitch_gt, frame_offset=args.pitch_frame_offset)
        if args.align == "auto":
            values, how = align_pitch_frames(gt, pitch.select(np.isin(pitch.frames, frames)))
            gt.values = values
            report["pitch_alignment"] = how
        report["pitch"] = evaluate_pitch(
            gt, pitch, tau=args.tau, match_m=args.match_m, frames=frames
        )
    text = json.dumps(report, indent=2, default=str)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    print(text)
    return 0


# --------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="topotrack",
        description="Metric football tracking from a single fixed camera.",
    )
    parser.add_argument("--version", action="version", version=f"topotrack {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    p = sub.add_parser("keypoints", help="list the named pitch keypoints")
    _add_pitch_args(p)
    p.add_argument("--image", help="write a numbered top-view diagram to this PNG")
    p.add_argument("--template", help="write a points JSON template to fill in")
    p.set_defaults(func=cmd_keypoints)

    p = sub.add_parser("background", help="median background image of a fixed-camera video")
    p.add_argument("source", help="video file")
    p.add_argument("-o", "--output", default="background.png")
    p.add_argument("--frames", type=int, default=40, help="frames to sample (40)")
    p.set_defaults(func=cmd_background)

    p = sub.add_parser("calibrate", help="calibrate the camera against the pitch")
    p.add_argument("source", help="video file or a background image")
    p.add_argument("--model", choices=["pinhole", "fisheye", "panorama"], required=True)
    p.add_argument("-o", "--output", default="calibration.json")
    p.add_argument("--points", help="JSON with marked keypoints {name: [u, v]}")
    p.add_argument("--check-points", help="JSON with check points, not used in the solution")
    p.add_argument("--no-lines", action="store_true", help="use the marked points only")
    p.add_argument(
        "--placement",
        choices=["side", "end"],
        default="side",
        help="camera beside the pitch (side) or behind the left goal (end)",
    )
    p.add_argument(
        "--distortion", choices=["auto", "none", "radial1", "radial2", "full"], default="auto"
    )
    p.add_argument("--free-principal-point", action="store_true")
    p.add_argument("--frames", type=int, default=40, help="video frames for the background")
    p.add_argument("--overlay", help="write the background with the fitted pitch lines")
    _add_pitch_args(p)
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("detect", help="detect people and the ball in every frame")
    p.add_argument("source", help="video file")
    p.add_argument("-o", "--output", default="detections.parquet", help=".parquet or .csv")
    _add_detector_args(p)
    _add_range_args(p)
    p.set_defaults(func=cmd_detect)

    p = sub.add_parser("track", help="track people and the ball on the pitch")
    p.add_argument("source", help="video file")
    p.add_argument("--calibration", required=True, help="calibration.json from calibrate")
    p.add_argument("-o", "--output", default="tracks.parquet", help=".parquet or .csv")
    p.add_argument("--detections", help="use detections saved by the detect command")
    p.add_argument("--fps", type=float, help="frame rate, if the video reports a wrong one")
    _add_detector_args(p)
    _add_range_args(p)
    p.set_defaults(func=cmd_track)

    p = sub.add_parser("run", help="calibrate, track and write all outputs for one video")
    p.add_argument("source", help="video file")
    p.add_argument("--out", default="results", help="output folder (results)")
    p.add_argument("--model", choices=["pinhole", "fisheye", "panorama"], help="camera model")
    p.add_argument("--calibration", help="use this calibration.json instead of calibrating")
    p.add_argument("--points", help="JSON with marked keypoints for the calibration")
    p.add_argument("--placement", choices=["side", "end"], default="side")
    p.add_argument("--detections", help="use detections saved by the detect command")
    p.add_argument("--fps", type=float, help="frame rate, if the video reports a wrong one")
    p.add_argument("--no-birdseye", action="store_true", help="skip the bird's-eye video")
    p.add_argument("--csv", action="store_true", help="also write tracks.csv")
    _add_detector_args(p)
    _add_range_args(p)
    _add_pitch_args(p)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("evaluate", help="compare tracks with ground truth")
    p.add_argument("tracks", help="tracks.parquet from track or run")
    p.add_argument("--mot-gt", help="MOTChallenge gt.txt with image boxes")
    p.add_argument("--mot-frame-offset", type=int, default=-1, help="added to MOT frames (-1)")
    p.add_argument("--pitch-gt", help="pitch positions: game state JSON or CSV")
    p.add_argument("--pitch-frame-offset", type=int, default=0)
    p.add_argument(
        "--align",
        choices=["auto", "none"],
        default="auto",
        help="find the mirror and origin of the ground truth pitch axes (auto)",
    )
    p.add_argument("--frames", help="evaluate frames START:STOP (default: those tracked)")
    p.add_argument("--step", type=int, default=1, help="frame step used when tracking")
    p.add_argument("--tau", type=float, default=5.0, help="HOTA distance scale on the pitch, m")
    p.add_argument("--match-m", type=float, default=2.0, help="match distance on the pitch, m")
    p.add_argument("-o", "--output", help="write the results to this JSON file")
    p.set_defaults(func=cmd_evaluate)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
