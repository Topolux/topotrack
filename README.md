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
