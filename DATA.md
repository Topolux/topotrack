# Data and model weights

Datasets are never committed to this repository. Download scripts and loaders point
to the original source, and each user accepts the dataset terms themselves.

Datasets fall into two tiers:

- **Training tier.** The license allows commercial use. Data in this tier may be used
  to train model weights that are shipped with Topotrack.
- **Evaluation tier.** Research-only data, or data whose license is unclear. It may
  be used to measure accuracy and in papers. It is never used to train shipped weights.
  Evaluation code that uses it lives in `topotrack.evaluate`, never in training scripts.
  See [EVALUATION.md](EVALUATION.md).

| Dataset | Content | Camera | License and access | Tier |
|---|---|---|---|---|
| SoccerTrack v2 | 10 amateur university matches, about 900 min; per-frame pitch coordinates (m), track ids, teams for players, goalkeepers and referees | Fixed 4K panorama stitched from three cameras | Videos and annotations CC BY 4.0, code MIT. Gated download on Hugging Face (users share contact details) | Training (with attribution) |
| TeamTrack | Football, basketball, handball; boxes with persistent ids and teams | Fixed fisheye side view, drone top view | Paper CC BY 4.0; data license not verified | Evaluation until the license is confirmed |
| SoccerTrack v1 | 20 clips of 30 s, boxes and player GNSS (CSV) | Fixed 8K fisheye, 4K drone | No license found | Evaluation, after the authors confirm |
| Alfheim | 3 matches, ZXY sensor positions at 20 Hz | Camera array and panorama | Non-commercial research only; no player or club performance profiling | Evaluation (position accuracy only) |
| SoccerNet GSR | 200 clips of 30 s, pitch line points, athlete positions, roles, teams | Moving broadcast camera | Annotations public without a stated license; raw videos under an NDA | Evaluation (benchmark only) |
| WorldPose | 2022 World Cup 3D poses and camera parameters | Broadcast cameras | Academic use on request; images owned by FIFA | Not used |

Attribution for SoccerTrack v2: Scott, A. et al., SoccerTrack v2, released under
CC BY 4.0, https://github.com/AtomScott/SoccerTrack.

## Model weights

Topotrack does not ship trained weights yet. Detection uses pretrained RF-DETR weights
(Apache-2.0 sizes Nano, Small, Medium and Large only), which RF-DETR downloads from its
own source on first use. Sizes released under the Platform Model License are rejected.

Every weight file that Topotrack ships in the future will come with a model card that
lists its training data, the starting weights and their licenses. Weights pretrained on
Objects365, or released under the Platform Model License, are never used as a starting
point.

## Personal data

Football videos show identifiable people. Use footage only with the consent of the
people recorded, and follow the data protection law that applies to you (KVKK in
Türkiye, GDPR in the EU). Players under 18 need consent from a parent or guardian.
