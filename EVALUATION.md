# Evaluation

`topotrack evaluate` compares a `tracks.parquet` file with ground truth. It reports:

- **Image tracking**, against boxes in MOTChallenge format: HOTA (with DetA, AssA and
  LocA, computed as in TrackEval), MOTA, IDF1 and ID switches.
- **Pitch tracking**, against positions in meters: HOTA with a distance similarity
  (a 5 m scale by default, `--tau`), MOTA and IDF1 with a 2 m match distance
  (`--match-m`), the position error (RMSE, median, 95th percentile) and the share of
  people put in the right team.

The code is in `src/topotrack/evaluate.py` and is tested on hand-worked examples in
`tests/test_evaluate.py`.

## SoccerTrack v2

SoccerTrack v2 is on Hugging Face as the dataset `atomscott/soccertrack-v2`, under
CC BY 4.0. The download is gated: sign in to Hugging Face, open the dataset page and
accept its terms first. The full set is very large (10 matches of 4K video), so start
with one match and a short part of it.

```bash
pip install huggingface_hub
# List the files, then fetch one match's video and annotations
python -c "from huggingface_hub import list_repo_files as f; print(*f('atomscott/soccertrack-v2', repo_type='dataset'), sep='\n')"
huggingface-cli download atomscott/soccertrack-v2 --repo-type dataset \
    --include "<match folder>/*" --local-dir soccertrack-v2
```

Check the dataset card for the current folder layout. At the time of writing it had,
per match, the panorama video, MOTChallenge boxes (`gt.txt`, frames counted from 1)
and pitch positions as game-state JSON records.

Track one minute (1500 frames at 25 fps) and compare:

```bash
topotrack run soccertrack-v2/<video>.mp4 --out results/ --model panorama \
    --start 0 --stop 1500 --device cuda
topotrack evaluate results/tracks.parquet \
    --mot-gt soccertrack-v2/<match>/gt/gt.txt \
    --pitch-gt soccertrack-v2/<match>/<positions>.json \
    --frames 0:1500 -o results/evaluation.json
```

Notes:

- `--mot-frame-offset` (default -1) turns MOTChallenge's 1-based frames into
  Topotrack's 0-based frames. `--pitch-frame-offset` does the same for the pitch file
  (default 0).
- The direction of the pitch axes and the place of the origin in the game-state files
  were not confirmed. `--align auto` (the default) tries the four mirror images and a
  center or corner origin and keeps the one that fits best; the report says which one
  it chose.
- The boxes in `gt.txt` are in the full-size panorama, so run Topotrack on the
  original video, not a resized copy.
- If automatic calibration fails on the panorama, mark a few pitch points by hand
  (`topotrack calibrate --points`) and pass the result with `--calibration`.

No SoccerTrack v2 numbers are given here yet; they will be added once a run on the
real data has been checked.

## Synthetic benchmark

`tools/synthetic_benchmark.py` runs the tracker on synthetic matches for each camera
model, where the truth is exact. Detections are made from the true boxes, with edge
noise of 3% of the box height, 10% missed people, about one false detection per frame
and 30% missed balls. It tests the tracking, smoothing and team code; it says nothing
about how the detector does on real video.

```bash
python tools/synthetic_benchmark.py --frames 250 -o synthetic_benchmark.json
```

Results with the default seed (250 frames, 23 people):

| Camera | Image HOTA | Image MOTA | Image IDF1 | Pitch HOTA | Pitch RMSE | Team accuracy | Role accuracy |
|---|---|---|---|---|---|---|---|
| Pinhole | 0.687 | 0.892 | 0.931 | 0.979 | 0.073 m | 1.00 | 1.00 |
| Fisheye | 0.615 | 0.794 | 0.891 | 0.996 | 0.083 m | 1.00 | 1.00 |
| Panorama | 0.654 | 0.845 | 0.918 | 0.996 | 0.083 m | 1.00 | 1.00 |

Image HOTA is lower than pitch HOTA mostly because of the box noise: box overlap
punishes a few pixels of error on a small, far player much more than a distance of a
few centimeters on the pitch does.
