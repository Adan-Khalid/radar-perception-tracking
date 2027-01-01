# Project plan: pedestrians, cyclists and cars from one radar chip

Status (2026-11-18): pipeline built and checked on all 22 recordings; test day scored once with frozen settings (`reports/final/`). README, design report and figures written. Still open: the MATLAB Online cross-check run, the TI estimator screenshot and the replay GIF.

## Problem

Small 77 GHz radar chips are cheap and keep working in the dark, in rain and against the sun, where cameras struggle. The hard part is what comes after the chip: each frame is a block of raw samples, and the people who build driver-assistance and robot perception have to turn it into objects with a position, a speed, an identity over time and a class. Pedestrians and cyclists close to a car are the case that matters most and the hardest: they are small, slow, and close together.

Who has this problem: radar perception engineers at car and robot makers and their suppliers, and anyone building low-cost radar sensing for streets, parking areas or campuses.

## Goal

Build and measure the full chain on real recordings from a TI AWR1843 board (2 transmit, 4 receive antennas):

raw samples, then range, speed and angle, then detections, then objects, then tracks, then a class (pedestrian, cyclist, car), all checked against the labelled objects and track IDs in the recordings, on a recording day the system never saw during tuning.

## Measurable objectives

| Objective | Metric | Reference |
| --- | --- | --- |
| Signal chain is correct | synthetic targets recovered at the injected range, speed and angle (tests); same range-Doppler map as an independent MATLAB run on one frame (maximum difference reported) | tests, MATLAB Online |
| Detection | recall and precision of labelled objects per frame, by class and by range | labels, matched with gates tuned on the tuning days |
| Tracking | MOTA, IDF1, ID switches (HOTA if the toolkit supports it) | label track IDs |
| Classification | macro-F1 over pedestrian, cyclist, car; per-class recall; confusion matrix | label classes |
| Own speed | estimated platform speed per sequence; moving vs parked flag | consistency checks (no odometry in the data) |
| Runtime | milliseconds per frame on a laptop CPU | timing log |

Every result is reported against a baseline on the same split. No target numbers are set in advance.

## Data

Raw ADC recordings from a TI AWR1843 board, University of Washington (IEEE DataPort, doi 10.21227/xm40-jx59), CC BY 4.0. 22 sequences of about 30 s at 30 frames per second, campus roads and parking lots, daytime. Details, sizes and limits in `DATA_CARD.md`.

Split by recording day, fixed before tuning: tune on 2019-04-09 and 2019-04-30 (12 sequences), validate on 2019-05-09 (5), test once on 2019-05-29 (5).

## Pipeline

```mermaid
flowchart LR
  A[Raw ADC frame<br/>128 x 255 x 4 x 2] --> B[Range FFT<br/>per chirp]
  B --> C[Doppler FFT<br/>across 255 chirps]
  C --> D[TDM-MIMO phase fix<br/>and speed unwrapping]
  D --> E[Angle FFT<br/>8 virtual antennas]
  C --> F[CFAR on range-Doppler]
  E --> G[Point cloud<br/>range, angle, speed, power]
  F --> G
  G --> H[Own speed from<br/>static points]
  H --> I[Doppler-aware<br/>clustering]
  I --> J[Kalman tracker<br/>gating, assignment,<br/>track birth and death]
  J --> K[Per-track classifier<br/>micro-Doppler features]
  K --> L[Evaluation against<br/>labelled tracks]
```

## Modules and the maths behind them

| Module | What it does | Key maths or choice |
| --- | --- | --- |
| `io` | reads frames, labels and images; checks shapes and frame alignment | sample order and dtype confirmed on the data |
| `cube` | range FFT along each chirp, Doppler FFT across chirps, windows | beat frequency f_b = S * 2R / c; range resolution c / 2B; Hann vs Chebyshev windows (sidelobes against resolution) |
| `mimo` | virtual array from 2 TX x 4 RX; correction of the phase a moving object gains between the two transmitters; speed unwrapping | phase error 2 pi f_D Tc / 2 between TX1 and TX2 chirps; with wrapped speed the correction is wrong by pi, so both hypotheses are tested and the sharper angle peak wins |
| `cfar` | CA-CFAR (baseline) and OS-CFAR (better near strong neighbours) on the range-Doppler power map | threshold factor from the target false-alarm rate; false-alarm rate checked on empty cells |
| `egomotion` | platform speed from the Doppler of static objects | static points follow v_r = -v cos(theta); robust line fit (RANSAC) |
| `cluster` | groups points into objects | DBSCAN with a distance that weights position and speed |
| `tracker` | follows objects frame to frame | constant-velocity Kalman filter, Mahalanobis gating, assignment by the Hungarian method, M-of-N confirmation and deletion; speed unwrapping from the track's own velocity |
| `classify` | pedestrian, cyclist or car per track | hand features (size, speed, Doppler spread) with a random forest as baseline; small CNN on per-track micro-Doppler patches |
| `evaluate` | matching and scores | gated assignment to labels; MOTA and IDF1 from py-motmetrics; macro-F1 |
| `replay` | writes a Rerun recording per sequence | camera, bird's-eye points and tracks, range-Doppler map on one timeline |

Each core module gets a section in `LEARNING.md`: the maths, the design choice, the alternatives rejected, and three questions with short answers.

## Baselines first, then one improvement at a time

| Stage | Baseline | Improvement(s), each logged in `EXPERIMENTS.md` |
| --- | --- | --- |
| Angle | no TDM-MIMO correction | correction; correction with speed unwrapping |
| Detection | CA-CFAR | OS-CFAR |
| Clustering | DBSCAN on position only | Doppler-aware distance |
| Tracking | nearest-neighbour ID carry-over, no filter | Kalman with gating and track management; then speed unwrapping in the tracker |
| Classification | hand features + random forest | CNN on micro-Doppler patches |

A second, independent tracker (Stone Soup) runs on the same detections to check the tracker. If a licensed MATLAB becomes available, Sensor Fusion and Tracking Toolbox trackers (`trackerGNN`, `trackerJPDA`) with `trackCLEARMetrics` give a third comparison.

## Tools

| Tool | Use | Cost |
| --- | --- | --- |
| Python 3.12, uv, NumPy, SciPy | signal chain, CFAR, Kalman filter | free |
| scikit-learn | DBSCAN, random forest | free |
| PyTorch (CPU; a free cloud GPU only if training is slow) | micro-Doppler CNN | free |
| Stone Soup | independent tracker check | free (MIT) |
| py-motmetrics | MOTA, IDF1 | free (MIT) |
| Rerun | replay viewer, hero animation | free (Apache-2.0 / MIT) |
| MATLAB Online (free tier) | one-frame cross-check | free, 20 h per month |
| TI mmWave Sensing Estimator | radar limits screenshot | free web tool (account need to check) |
| ruff, pytest, GitHub Actions | lint, tests, CI on synthetic data | free |

## Risks

| Risk | Response |
| --- | --- |
| Reference positions come from the camera and carry their own error | measure the offset on tuning days; match with gates in range and angle; state it in the README |
| Coarse angle (about 14 degrees) merges nearby objects | tracking and Doppler separate them; report merged cases as a known failure |
| Fast cars wrap around in Doppler (about +-8.1 m/s computed limit) | two-hypothesis MIMO correction and tracker-based unwrapping; wrapped cases reported separately |
| Test day missing a class | counted when the data is first checked, before tuning; split changed and logged if needed |
| Download link stops working | IEEE DataPort copy; SHA-256 of downloaded files recorded |

## Reproducing the results

Every number in the README comes from these commands, run from the repository folder (PowerShell or bash). Each script prints what it wrote. The day lists are the split in `configs/split.yaml`:

- tuning: `2019_04_09_bms1000 2019_04_09_cms1000 2019_04_09_css1000 2019_04_09_pms1000 2019_04_09_pms2000 2019_04_09_pms3000 2019_04_30_cm1s000 2019_04_30_mlms000 2019_04_30_mlms001 2019_04_30_pbms002 2019_04_30_pbss000 2019_04_30_pcms001`
- validation: `2019_05_09_bm1s007 2019_05_09_cm1s003 2019_05_09_mlms003 2019_05_09_pbms004 2019_05_09_pcms002`
- test: `2019_05_29_bcms000 2019_05_29_cm1s014 2019_05_29_mlms006 2019_05_29_pbms007 2019_05_29_pcms005`

Below, `<tuning>`, `<validation>` and `<test>` stand for those lists.

1. Data (15.8 GB for all 22; one recording is about 0.8 GB):
   `uv run python scripts/download_sequences.py --sequences <tuning> <validation> <test>`
2. Radar limits and the convention checks:
   `uv run python scripts/radar_limits.py`, then `uv run python scripts/check_angle.py 2019_04_09_pms1000 2019_04_30_mlms000` and `uv run python scripts/plot_angle.py`.
3. Detection (both CFAR methods, cached point clouds):
   `uv run python scripts/run_detection.py <tuning> <validation> <test>`, then
   `uv run python scripts/evaluate_detection.py <tuning> --tag tuning_12seq`,
   `uv run python scripts/plot_detection.py --tag tuning_12seq` and
   `uv run python scripts/check_egomotion.py`.
4. Clustering grid on the tuning days: `uv run python scripts/run_clustering.py --tag tuning_12seq`, then `uv run python scripts/plot_clustering.py --tag tuning_12seq`.
5. Tracking on the tuning days: `uv run python scripts/run_tracking.py --sequences <tuning> --tag tuning_12seq_eps1.0`.
6. Track dataset and classifier on the validation day: `uv run python scripts/build_track_dataset.py`, then `uv run python scripts/train_classifier.py --tag validation_rehearsal --no-cnn`.
7. Validation day: `uv run python scripts/evaluate_detection.py <validation> --tag validation_day_d19`, `uv run python scripts/run_tracking.py --sequences <validation> --tag validation_day_d19`, `uv run python scripts/summarise_final.py --tag validation_day_d19 --classification-tag validation_rehearsal`.
8. Freeze the settings: `uv run python scripts/freeze_settings.py` (writes `reports/final/frozen_settings.txt`).
9. Test day, first scoring:
   `uv run python scripts/evaluate_detection.py <test> --tag test_day`,
   `uv run python scripts/run_tracking.py --sequences <test> --tag test_day`,
   `uv run python scripts/build_track_dataset.py --sequences <test>`,
   `uv run python scripts/train_classifier.py --tag test_day_final --no-cnn --final`,
   `uv run python scripts/summarise_final.py --tag test_day --classification-tag test_day_final` and
   `uv run python scripts/plot_final.py --tag test_day`.
10. Transmitter timing and tracking controls (D22, E18; second scoring of the test day): `uv run python scripts/check_tx_timing.py`, then `uv run python scripts/score_controls.py` and `uv run python scripts/check_scoring.py` (E19). The result without one recording: `uv run python scripts/summarise_final.py --tag test_day --classification-tag test_day_final --exclude-sequences 2019_05_29_pcms005`. The frame offset (D8): `uv run python scripts/check_offset.py 2019_04_09_pms1000 2019_04_30_mlms000`.
11. Figures for the README: `uv run python scripts/plot_tracking.py --sequence 2019_05_29_mlms006`, `uv run python scripts/make_hero.py --sequence 2019_05_29_pbms007 --frame 357`, `uv run python scripts/make_demo.py`, `uv run python scripts/make_replay.py --sequence 2019_04_30_mlms000`.

The CNN runs in `docs/EXPERIMENTS.md` (E13 to E15) are the same `train_classifier.py` without `--no-cnn`, with the options listed there.

## Limits stated up front

Research and education use. Recordings from one campus area in 2019, daytime only, one radar. Results describe this data and split, not road safety performance.
