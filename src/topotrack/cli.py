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

    from topotrack.autocalib import AutoCalibrationError, auto_calibrate
    from topotrack.calibration import calibrate
    from topotrack.draw import draw_pitch_overlay
    from topotrack.io import background_image

    pitch = _pitch(args)
    points = [p for p in _read_points(args.points, pitch) if None not in p.uv]
    checks = [p for p in _read_points(args.check_points, pitch) if None not in p.uv]
    image = background_image(args.source, args.frames)
    h, w = image.shape[:2]

    result = None
    if points and args.no_lines:
        result = calibrate(
            args.model,
            (w, h),
            points,
            pitch=pitch,
            distortion=args.distortion,
            free_principal_point=args.free_principal_point,
            check_points=checks,
        )
    else:
        try:
            result = auto_calibrate(
                image,
                args.model,
                pitch=pitch,
                placement=args.placement,
                points=points,
                check_points=checks,
                distortion=args.distortion,
                free_principal_point=args.free_principal_point,
            )
        except AutoCalibrationError as exc:
            if len(points) >= 4:
                print(f"Line refinement failed ({exc}); using the marked points only.")
                result = calibrate(
                    args.model,
                    (w, h),
                    points,
                    pitch=pitch,
                    distortion=args.distortion,
                    free_principal_point=args.free_principal_point,
                    check_points=checks,
                )
                result.notes.append("line refinement failed; points only")
            else:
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
