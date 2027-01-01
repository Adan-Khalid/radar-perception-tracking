# v1.0.1

Corrects a wrong conclusion of v1.0.0 about the radar's angles and says more precisely what the tracking and classification results show. No published result changes: point clouds, tracks, classifier and `reports/final/` are the same files as before.

## What was wrong

- **The two-transmitter correction.** v1.0.0 said that the textbook correction for the second transmitter's later firing makes angles worse, and that the published samples must already have been corrected. Both are wrong. A check without labels shows that the motion phase is in the recordings (slope 1.01 (0.93 to 1.05) on the tuning days, where 1 means present and 0 removed). The labels lean the same way as the uncorrected radar angle (0.71 (0.47 to 0.81) degrees per m/s), so they could not judge the correction. All published results were made without it, so azimuths of moving objects lean by about 0.8 degrees per m/s.
- **The tracking baseline.** 0.325 is the score of linking objects from one frame to the next, with no track management. A nearest-neighbour tracker with the Kalman tracker's own confirmation and deletion rules reaches 0.475 on the test day, against 0.480 for the Kalman tracker. It also has fewer identity switches, 28 against 85. The gain comes from track management; a gain from the Kalman filter is not shown.
- **The classifier.** 0.821 against 0.749 macro-F1 is 15 against 14 of 18 tracks, and the 18 tracks follow at most 14 different objects. That does not show that the random forest is better.
- **The odd test recording.** v1.0.0 said that the labelled objects of 2019_05_29_pcms005 sit beside the radar, where it cannot see them. The radar does see them: for 92.5 % of the labelled positions a moving point has the labelled distance and speed (1.0 % by chance). The labels' direction is wrong. The recording still counts in every published number.
- **OS-CFAR and cyclists.** The advantage at 10 to 15 m (0.949 against 0.855) comes from the scoring gate, not from strong neighbours hiding cyclists. OS-CFAR does find more moving objects overall, also when a moving point is required (0.874 against 0.844 on the test day).
- **Detection by chance.** The detection rule is passed by 0.452 of the objects when the points come from another moment of the same recording. v1.0.0 did not say so.
- **Scenes.** The data card said that splitting by day keeps the same scenes on one side. A parking lot that looks the same appears on tuning and test days.
- **Labelled objects.** The 28 labelled objects in the tracking figure are label IDs; at most three objects are labelled at the same time.

## Test day, scored a second time

The two controls above were fixed first and then scored on every day. IDF1 on the test day (v1.0.0 had scored it once):

| | Linked frame to frame | Same, with track management | Kalman, position only | Kalman with speed |
| --- | --- | --- | --- | --- |
| No correction (v1.0.0) | 0.325 | 0.475 | 0.488 | 0.480 |
| With the correction | 0.369 | 0.493 | 0.514 | 0.468 |

The lead over frame-to-frame linking holds with either setting (+0.156 (+0.073 to +0.191) and +0.099 (+0.041 to +0.117); 95 % intervals from resampling recordings).

## New

`scripts/check_tx_timing.py`, `scripts/score_controls.py`, `scripts/check_scoring.py`, `src/radar_perception/tx_timing.py`, `src/radar_perception/controls.py`, fourteen tests, decision D22 and experiments E18 and E19.

## Still open

The shipped settings leave the correction off, so that they reproduce the published results. Turning it on means choosing the settings again on the tuning days and a new full run. The MATLAB cross-check of the first steps has not been run.

# v1.0.0

First release: raw samples from a TI AWR1843 radar board (77 GHz, 2 transmitters taking turns, 4 receivers) turned into tracked and classified pedestrians, cyclists and cars, and scored on a recording day that was held out until the end.

## What it does

- Reads single recordings out of the 15.8 GB public archive without downloading all of it, checking every file against the archive's CRC-32.
- Range, Doppler and angle FFTs over 8 virtual antennas, with the conventions (range direction, speed sign, frame alignment, antenna order) measured on the data. The conclusion drawn here about the transmitters' timing was wrong, see v1.0.1.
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

The wide intervals come mainly from one test recording with a wrong labelled direction (see v1.0.1); the result without it, decided after seeing the test day, is in `reports/final/test_day_without_2019_05_29_pcms005_summary.csv`.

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
