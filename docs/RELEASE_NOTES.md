# v1.0.0

First release: raw samples from a TI AWR1843 radar board (77 GHz, 2 transmitters taking turns, 4 receivers) turned into tracked and classified pedestrians, cyclists and cars, and scored on a recording day that was held out until the end.

## What it does

- Reads single recordings out of the 15.8 GB public archive without downloading all of it, checking every file against the archive's CRC-32.
- Range, Doppler and angle FFTs over 8 virtual antennas, with the conventions (range direction, speed sign, frame alignment, antenna order, transmitter timing) measured on the data.
- CA-CFAR and OS-CFAR detection with thresholds from the noise distribution.
- DBSCAN grouping of moving points and a Kalman tracker that also uses radial speed and recovers speeds beyond the 8.11 m/s wrap.
- A random forest that labels each track as pedestrian, cyclist or car from its size, speed and micro-Doppler.
- Scoring against the labelled tracks (MOTA, IDF1, macro-F1) with 95 % bootstrap intervals; a Rerun replay of camera, radar view and range-Doppler map on one timeline, and a 10 s demo animation.

## Key results

Test day 2019-05-29 (5 recordings), run once with settings fingerprinted beforehand (`reports/final/test_day_summary.csv`):

| Measure | Baseline | This release |
| --- | --- | --- |
| Moving objects detected | 0.878 (CA-CFAR) | 0.889 [0.481, 0.994] (OS-CFAR) |
| Identity kept over time (IDF1) | 0.325 (nearest neighbour) | 0.480 [0.178, 0.610] (Kalman tracker) |
| Tracking accuracy (MOTA) | 0.048 | 0.263 [-1.739, 0.736] |
| Class per track, macro-F1 (18 tracks) | 0.749 (speed only) | 0.821 [0.511, 1.000] (random forest) |

The wide intervals come from one test recording whose labelled objects sit beside the radar; the result without it, decided after seeing the test day, is in `reports/final/test_day_without_2019_05_29_pcms005_summary.csv`.

## How to run

```bash
uv sync --group dev
uv run pytest
uv run python scripts/download_sequences.py --sequences 2019_04_30_mlms000
uv run python scripts/run_detection.py 2019_04_30_mlms000
uv run python scripts/run_tracking.py --sequences 2019_04_30_mlms000 --tag quickstart
```

Every number in the README is reproduced by the commands in `docs/PROJECT_PLAN.md` ("Reproducing the results").

## Known limits

Parked radar only; 28.55 m range and +-8.11 m/s speed limit; about 14 degree angle resolution; camera-derived labels; OS-CFAR runs at under 5 frames per second on a laptop CPU. The MATLAB cross-check of the first steps (`matlab/crosscheck_frame.m`) is included and will be reported in a later update. Research and education use only.
