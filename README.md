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
