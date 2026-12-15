# Topotrack

Topotrack turns football video from a single fixed camera into metric pitch data.

- Pitch calibration for three camera models: pinhole with lens distortion, fisheye,
  and cylindrical panorama.
- Detection and tracking of players, goalkeepers, referees and the ball, with team
  assignment from jersey colors.
- Positions in pitch coordinates (meters), a bird's-eye map video, distance, speed
  and heatmaps.

Topotrack is released under the Apache License 2.0. All dependencies are permissively
licensed, so the tool can be used in research and in commercial products.

> Status: early development (v0.1.0.dev0). Interfaces may change.

## Install

```bash
pip install "topotrack @ git+https://github.com/Topolux/topotrack"
```

Detection needs the optional RF-DETR detector and PyTorch. Install the PyTorch build
for your machine first (CPU, CUDA or Apple MPS, see pytorch.org), then:

```bash
pip install "topotrack[detect] @ git+https://github.com/Topolux/topotrack"
```

The CUDA builds of PyTorch pull in NVIDIA's own runtime libraries, which are under
NVIDIA's license, not an open source one. The CPU build has no such parts.

## Calibrate the camera

The camera is calibrated once per fixed camera position. Topotrack builds a background
image from the median of many frames, which removes the players, and fits the pitch
line markings to it.

```bash
# Fully automatic, camera beside the pitch
topotrack calibrate match.mp4 --model pinhole -o calibration.json --overlay overlay.jpg

# With hand-marked points (at least 4, not all on one line) refined by the lines
topotrack keypoints --template points.json --image keypoints.png
topotrack background match.mp4 -o background.png
# fill in [u, v] pixel coordinates in points.json for the keypoints you can see
topotrack calibrate background.png --model panorama --points points.json -o calibration.json
```

Camera models:

| Model | Use for |
|---|---|
| `pinhole` | Ordinary lenses, with radial and tangential distortion |
| `fisheye` | Wide-angle and fisheye lenses (Kannala-Brandt equidistant model) |
| `panorama` | Cylindrical panoramas stitched from several cameras on a vertical axis |

Points may also be given as pitch coordinates in meters, for example
`{"points": {"12.0,-34.0": [812, 960]}}`. Use `--check-points` with a second file to
measure the accuracy on points that were not used in the solution. The report gives the
check point error on the pitch in meters and in pixels.

Check `overlay.jpg`: the red lines are the fitted pitch markings. If automatic
calibration cannot fit the lines well, it stops and asks for marked points.

## Detect and track

```bash
# Detect people and the ball in every frame and track them on the pitch
topotrack track match.mp4 --calibration calibration.json -o tracks.parquet

# Or keep the detections, to try tracking settings without running the detector again
topotrack detect match.mp4 -o detections.parquet --device cuda
topotrack track match.mp4 --calibration calibration.json --detections detections.parquet
```

The detector is RF-DETR with COCO weights. Only the sizes released under Apache-2.0 are
offered: `rfdetr-nano`, `rfdetr-small`, `rfdetr-medium` (default) and `rfdetr-large`.
The frame is also cut into overlapping 640 px tiles, so the small ball is found; this
costs time, and `--no-tiles` turns it off.

People are tracked on the pitch plane in meters. The pixel error of each detection is
carried to the pitch through the camera model, so the tracker knows that far players
are measured less precisely. Teams come from the shirt colors; players whose colors
fit neither team are goalkeepers when they stay in a penalty area, and referees
otherwise. The ball is tracked in the image, and gaps of up to 12 frames are filled.

`tracks.parquet` has one row per track and frame: `frame`, `time` (seconds),
`track_id`, `kind` (`person` or `ball`), `team` (0, 1, or -1), `role` (`player`,
`goalkeeper`, `referee`, `unknown`, `ball`), the pitch position `x, y` in meters, the
velocity `vx, vy` and `speed` in m/s, the image box `x0, y0, x1, y1`, `score`,
`detected` (false where the position was predicted through a short gap) and
`interpolated` (ball rows filled between detections). The ball's pitch
position is its ground projection, which is only right while the ball is on the
ground.

The COCO weights are not trained on football. Fine-tuning on football footage would
help most with the ball and with players in crowded scenes.

## Run everything

```bash
topotrack run match.mp4 --out results/
# Faster: calibrate once, use a GPU, and look at a part of the video
topotrack run match.mp4 --out results/ --calibration calibration.json --device cuda \
    --start 0 --stop 1500
```

`run` calibrates the camera (unless `--calibration` is given), detects and tracks, and
writes to the output folder:

- `calibration.json` and `calibration_overlay.jpg`: the camera and the pitch lines
  drawn on the first frame, to check the calibration by eye.
- `tracks.parquet` (and `tracks.csv` with `--csv`): the tracks described above.
- `report.json`: per track the time seen, distance, top and mean speed, distance at
  high intensity (above 5.5 m/s) and sprinting (above 7 m/s), and the number of
  sprints; per team the totals and the mean team length, width and center; for the
  ball the share of frames where it was seen.
- `birdseye.mp4`: the pitch from above with every person in their team color and a
  short trail.
- `heatmap_team0.png`, `heatmap_team1.png`: where each team's players spent their time.

Distances come from the smoothed positions, and steps faster than 12 m/s are clipped.
One person can get several tracks when they are lost for a while, so per-track numbers
can be split across tracks.

## Evaluate

```bash
topotrack evaluate results/tracks.parquet --mot-gt gt.txt --pitch-gt positions.json
```

compares tracks with ground truth boxes and pitch positions (HOTA, MOTA, IDF1 and the
position error in meters). [EVALUATION.md](EVALUATION.md) explains how to run it on
SoccerTrack v2 and gives the results of the synthetic benchmark.

## Pitch coordinates

The origin is the center spot. The x axis runs along the touchlines, the y axis along
the halfway line, both in meters. The pitch size is read from the user and defaults to
105 m by 68 m.

## Data

See [DATA.md](DATA.md) for the datasets, their licenses and how each one is used.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Outside contributions need the
[Contributor License Agreement](CLA.md).

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
