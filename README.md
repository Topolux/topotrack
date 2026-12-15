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

`tracks.parquet` has one row per track and frame: `frame`, `time`, `track_id`, `kind`
(`person` or `ball`), the box `x0, y0, x1, y1`, `score`, the pitch position `x, y`,
its covariance `cov_xx, cov_xy, cov_yy`, `detected`, `interpolated`, `team` (0, 1, or
-1) and `role` (`player`, `goalkeeper`, `referee`, `unknown`, `ball`). The ball's pitch
position is its ground projection, which is only right while the ball is on the
ground.

The COCO weights are not trained on football. Fine-tuning on football footage would
help most with the ball and with players in crowded scenes.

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
