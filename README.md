# Pedestrians, cyclists and cars from one radar chip

**Raw 77 GHz signals from a TI AWR1843 radar board, turned into tracked and classified road users, and scored once on a recording day the system never saw: identities kept over time (IDF1) 0.48 against 0.33 for the simple baseline, and the right class for 15 of 18 tracks.**

![Python](https://img.shields.io/badge/python-3.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![CI](https://github.com/Adan-Khalid/radar-perception-tracking/actions/workflows/ci.yml/badge.svg)
![Data](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey)

<p align="center">
  <img src="assets/demo.gif" alt="Ten-second animation. Left: camera view of a parking lot where a pedestrian and a cyclist move about. Middle: the radar's bird's-eye view, where one track with a short trail follows each of them at or near their labelled boxes, 7 to 15 m ahead. Right: the range-Doppler map, with the two moving returns changing range and speed." width="860">
</p>
<p align="center"><em>Ten seconds of a held-out test-day recording, in real time. The tracks come from the radar alone; the camera is only there for reference (<code>scripts/make_demo.py</code>).</em></p>

## In plain words

Many new cars carry a small radar chip. It keeps working in the dark, in rain and against the sun, where cameras struggle. But a radar does not give a picture: every 33 ms it gives a block of raw numbers. I took real recordings from a TI radar chip on campus streets and parking lots and wrote the whole chain myself: turn the raw numbers into distance, speed and direction; find what is really there; group the points into objects; follow each object over time; and decide whether it is a pedestrian, a cyclist or a car. Every step is checked against the people and vehicles labelled in the recordings, and the final numbers come from a recording day that was kept aside until the end.

## Results at a glance

Held-out test day (2019-05-29, 5 recordings), run once with settings frozen beforehand. Brackets: 95 % intervals over recordings (detection, tracking) or tracks (classes).

| What is measured | Baseline | This project | Source |
| --- | --- | --- | --- |
| Moving people and vehicles detected | 0.878 (CA-CFAR) | **0.889** [0.481, 0.994] (OS-CFAR) | `reports/final/test_day_summary.csv` |
| Identities kept over time (IDF1) | 0.325 (nearest neighbour) | **0.480** [0.178, 0.610] (Kalman tracker) | same |
| Tracking accuracy (MOTA) | 0.048 | **0.263** [-1.739, 0.736] | same |
| Pedestrian, cyclist or car, per track (macro-F1, 18 tracks) | 0.749 (speed only) | **0.821** [0.511, 1.000] (random forest) | same |

The intervals are wide because one of the five test recordings is labelled for objects the radar cannot see: its labelled car and cyclist sit 73 to 86 degrees to the side, while the moving objects the radar sees in front of it are unlabelled. Leaving that recording out (decided after seeing the result, so shown separately): 0.977 of moving objects detected, IDF1 0.570 against 0.397, MOTA 0.592 against 0.473 (`reports/final/test_day_without_2019_05_29_pcms005_summary.csv`).

## The problem

Driver-assistance and robot perception need to know where pedestrians and cyclists are, where they are going and what they are, in conditions where cameras fail. A single low-cost radar chip measures distance and speed directly, but its raw output is a cloud of reflections with no identity and no class, its angle resolution is coarse (about 14 degrees here), and speeds above its limit wrap around. Turning that into stable, labelled objects is the work in between, and it is usually hidden inside the chip vendor's software.

## Approach

```mermaid
flowchart LR
    A[Raw ADC frame<br/>128 samples x 255 chirps<br/>x 4 RX x 2 TX] --> B[Range FFT]
    B --> C[Doppler FFT]
    C --> D[OS-CFAR<br/>detection]
    C --> E[Angle FFT over<br/>8 virtual antennas]
    D --> F[Point cloud<br/>range, speed, angle]
    E --> F
    F --> G[DBSCAN on<br/>moving points]
    G --> H[Kalman tracker<br/>gating, assignment,<br/>speed unwrapping]
    H --> I[Per-track features<br/>and micro-Doppler]
    I --> J[Random forest:<br/>pedestrian, cyclist, car]
    H --> K[Scored against<br/>labelled tracks]
    J --> K
```

Each frame is turned into distance and speed with two FFTs, and into direction with a third FFT across the 8 virtual antennas that two transmitters and four receivers form. OS-CFAR (an ordered-statistic detector) finds what stands out from its own neighbourhood, so a strong car does not hide a cyclist next to it. Moving detections are grouped with DBSCAN and followed by a constant-velocity Kalman filter that also uses each object's measured speed; because speeds above 8.11 m/s wrap around, the speed is compared on a circle, and a new fast detection starts two candidate tracks so the true speed can win. Each track is then classified from its size, speed and micro-Doppler (the extra speeds of swinging legs and turning wheels). The maths and the design choices are in [docs/LEARNING.md](docs/LEARNING.md); the engineering write-up is [docs/DESIGN_REPORT.md](docs/DESIGN_REPORT.md).

## What I did

**1. Read the chip's limits from its settings.** 0.223 m range resolution, 28.55 m maximum range, +-8.11 m/s before speed wraps, about 14.3 degrees angle resolution (`reports/data/radar_limits.csv`; `tests/test_radar_config.py` checks them against hand calculation and the values quoted in the dataset paper).

**2. Turned raw samples into distance and speed, and checked the conventions on real data** instead of assuming them: range direction, speed sign and the frame alignment of radar and labels (cars pinned it to 0 frames).

<p align="center"><img src="reports/figures/frame_chain_2019_04_30_mlms000_89.png" alt="Four panels: camera frame with a car, a pedestrian and a cyclist; raw I and Q samples of one chirp; range profile with markers at the labelled ranges of the three objects; range-Doppler map with the pedestrian and cyclist near zero speed and the car moving away near the right edge of the speed axis." width="720"></p>
<p align="center"><em>One frame through the chain: the range peaks line up with the labelled pedestrian, cyclist and car, and the car moving away sits near the edge of the speed axis.</em></p>

**3. Found direction with the 8-antenna array, and measured instead of assumed.** The textbook correction for the two transmitters firing at different times made angles worse on this recording; the samples behave as if it had already been applied, so it is switched off (median angle error 1.08 degrees on 2,065 moving objects, `reports/checks/angle_summary.csv`).

<p align="center"><img src="reports/figures/angle_error_vs_speed.png" alt="Median angle error against measured radial speed. Without correction the measured error stays near zero at all speeds; with the textbook correction it follows the dotted synthetic curve of a recording whose motion phase was already removed." width="640"></p>
<p align="center"><em>With the textbook correction, the measured angle error follows the simulation of an already-corrected recording; without it, the error stays flat.</em></p>

**4. Detected with CFAR, with thresholds from the noise model.** Each cell sums 8 antenna channels, so its noise follows a Gamma(8) law; the cell-averaging threshold is an F-distribution quantile and the ordered-statistic one an integral over a Beta distribution, both checked on simulated noise (`tests/test_cfar.py`). OS-CFAR keeps cyclists at 10 to 15 m that CA-CFAR loses next to stronger objects (0.949 against 0.855 on the tuning days, `reports/detection/tuning_12seq/recall_by_range.csv`).

<p align="center"><img src="reports/figures/detection_recall_vs_range.png" alt="Share of labelled pedestrians, cyclists and cars found against range for CA-CFAR and OS-CFAR; CA-CFAR drops to 0.855 for cyclists at 10 to 15 m." width="720"></p>
<p align="center"><em>Detection against range on the twelve tuning recordings.</em></p>

**5. Grouped points and followed them.** DBSCAN on moving points (the cluster size chosen by tracking quality, not clustering scores), then a Kalman filter with chi-square gating, Hungarian assignment and track confirmation; one predict-and-update step equals Stone Soup's to 1e-10 (`tests/test_tracker.py`).

<p align="center"><img src="reports/figures/tracks_2019_05_29_mlms006.png" alt="Bird's-eye paths of labelled pedestrians, cyclists and a car, with the baseline's many short jagged tracks on the left and the Kalman tracker's few smooth tracks on the right." width="720"></p>
<p align="center"><em>A test-day recording with 28 labelled objects: the baseline breaks them into 55 track IDs (counting tracks of 5 or more frames), the Kalman tracker into 16.</em></p>

**6. Told pedestrians, cyclists and cars apart.** Each track's beamformed micro-Doppler is cut into 1 s windows; a random forest on size, speed and Doppler features does best. A CNN on the micro-Doppler images was tried three ways and lost every time, because 47 training tracks are too few (logged in `docs/EXPERIMENTS.md`, E13 to E15).

<p align="center"><img src="reports/classification/test_day_final/micro_doppler_signatures.png" alt="One second of micro-Doppler for a pedestrian, a cyclist and a car: time on the horizontal axis, radial speed on the vertical." width="640"></p>
<p align="center"><em>One second of micro-Doppler per class on the test day.</em></p>

**7. Scored it once on a day it never saw**, with the settings fingerprinted first (`reports/final/frozen_settings.txt`).

<p align="center"><img src="reports/figures/results_test_day.png" alt="Dots with 95 percent interval bars for the baseline and the method used: detection recall, tracking MOTA and IDF1, and classification macro-F1 on the test day." width="760"></p>
<p align="center"><em>Baseline against the method used, at each stage, on the test day.</em></p>

## Results

All runs use `configs/pipeline.yaml` (and `configs/radar.yaml`, `configs/split.yaml`). Days are never mixed: tuning on 2019-04-09 and 2019-04-30 (12 recordings), choices checked on 2019-05-09 (5), test once on 2019-05-29 (5).

| Stage, metric | Day | Baseline | This project | File |
| --- | --- | --- | --- | --- |
| Detection, moving objects found | tuning | 0.982 (CA) | 0.993 (OS) | `reports/detection/tuning_12seq/summary.csv` |
| | validation | 0.963 | 0.989 | `reports/final/validation_day_d19_summary.csv` |
| | test | 0.878 | 0.889 | `reports/final/test_day_summary.csv` |
| Tracking MOTA / IDF1, all objects | tuning | 0.311 / 0.361 (nearest neighbour) | 0.512 / 0.570 (Kalman with speed) | `reports/tracking/tuning_12seq_eps1.0/summary.csv` |
| | validation | 0.015 / 0.232 | 0.168 / 0.279 | `reports/final/validation_day_d19_summary.csv` |
| | test | 0.048 / 0.325 | 0.263 / 0.480 | `reports/final/test_day_summary.csv` |
| Class per track, macro-F1 | validation | 0.324 (speed only) | 0.559 (random forest) | `reports/final/validation_day_d19_summary.csv` |
| | test | 0.749 | 0.821 | `reports/final/test_day_summary.csv` |

- **Speed beyond the limit:** on the tuning days, tracks labelled faster than 8.11 m/s are within 1.57 m/s of the labelled speed (median), against 5.87 m/s for the baseline tracker, which passes on the raw wrapped speed (`reports/tracking/tuning_12seq_eps1.0/speed.csv`, 218 and 234 matched frames); a synthetic 10 m/s target shown at -6.2 m/s is tracked at +10 m/s (`tests/test_tracker.py`). On the test day, the labelled speeds above the limit turned out to be jumps in the labels, so that day has no genuinely fast objects to check (`docs/EXPERIMENTS.md`, E17).
- **Run time on the laptop CPU (median per frame):** 22.0 ms for the FFTs, 193.6 ms for OS-CFAR and angles, 26.6 ms with CA-CFAR instead (`reports/detection/tuning_12seq/summary.csv`).
- **Why the validation day scores lower:** it is the busiest day, two of its recordings are full of labelled cars that never move (this pipeline follows moving objects), and its labels skip many frames inside tracks (`docs/EXPERIMENTS.md`, E16).

## Quickstart

```bash
git clone https://github.com/Adan-Khalid/radar-perception-tracking.git
cd radar-perception-tracking
uv sync --group dev
uv run pytest
# one recording (about 0.8 GB download, 1.3 GB on disk)
uv run python scripts/download_sequences.py --sequences 2019_04_30_mlms000
# about 5 minutes on a laptop CPU
uv run python scripts/run_detection.py 2019_04_30_mlms000
uv run python scripts/run_tracking.py --sequences 2019_04_30_mlms000 --tag quickstart
uv run python scripts/make_replay.py --sequence 2019_04_30_mlms000
uv run rerun data/cache/replay/2019_04_30_mlms000.rrd
```

The last command opens the replay in the Rerun viewer: camera, bird's-eye radar view with tracks and labelled boxes, and the range-Doppler map on one timeline. The full sequence of scripts behind every number is in [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md) under "Reproducing the results". An independent MATLAB version of the first steps is in [matlab/crosscheck_frame.m](matlab/crosscheck_frame.m) (runs in MATLAB Online, see [docs/MATLAB_CROSSCHECK.md](docs/MATLAB_CROSSCHECK.md)).

## Data

| Dataset | Size | Licence | Citation |
| --- | --- | --- | --- |
| [Raw ADC Data of 77GHz MMWave radar for Automotive Object Detection](https://github.com/Xiangyu-Gao/Raw_ADC_radar_dataset_for_automotive_object_detection) | 15.8 GB zip, 22 recordings; single recordings can be downloaded | CC BY 4.0 | Gao, Luo, Xing, Roy, Liu, IEEE Dataport, 2022, doi [10.21227/xm40-jx59](https://doi.org/10.21227/xm40-jx59) |

TI AWR1843 board, 2 transmitters taking turns and 4 receivers, 30 frames per second, camera images and per-frame labels with tracking IDs. The authors also ask users to cite X. Gao et al., "RAMP-CNN: A Novel Neural Network for Enhanced Automotive Radar Object Recognition", IEEE Sensors Journal, 21(4), 2021, doi [10.1109/JSEN.2020.3036047](https://doi.org/10.1109/JSEN.2020.3036047). Raw data is not in this repository: [data/README.md](data/README.md) has the download steps, and [docs/DATA_CARD.md](docs/DATA_CARD.md) the details and the label issues found.

## Limitations and next steps

- All recordings are from a parked radar; the own-speed estimator is tested on synthetic driving scenes only.
- Range up to 28.55 m, speed wraps at +-8.11 m/s, about 14 degrees angle resolution: two people side by side merge for a while.
- Only points moving faster than 0.3 m/s are grouped and tracked, so a person standing still or a parked car is detected but not followed.
- Ground truth comes from the camera: positions jump in places, labels skip frames, and one test recording is labelled for objects beside the radar.
- Few tracks for classification (18 on the test day), so the class scores have wide intervals; the micro-Doppler CNN needs more data than this to beat simple features.
- OS-CFAR and angles take about 0.19 s per frame on a laptop CPU, so the pipeline runs at under 5 frames per second, not the radar's 30.
- An independent MATLAB version of the first steps ([`crosscheck_frame.m`](matlab/crosscheck_frame.m)) is included but has not been run yet; its comparison will be added to `reports/` when it has.
- Research and education use only; nothing here is a safety function.
- **Next:** pre-train the micro-Doppler network on a larger dataset, a faster order-statistic filter, an interacting-multiple-model tracker for cars that turn, and recordings from a moving car.

## Tool experience summary

- NumPy and SciPy: range, Doppler and angle FFTs, CFAR thresholds from F and Beta distributions, Kalman filter and Hungarian assignment ([`cube.py`](src/radar_perception/cube.py), [`cfar.py`](src/radar_perception/cfar.py), [`tracker.py`](src/radar_perception/tracker.py))
- scikit-learn: DBSCAN with a hand-built distance, random forest and decision-tree classifiers ([`cluster.py`](src/radar_perception/cluster.py), [`train_classifier.py`](scripts/train_classifier.py))
- PyTorch: a micro-Doppler CNN, tried and reported as not better ([`train_classifier.py`](scripts/train_classifier.py))
- Stone Soup: reference Kalman filter my tracker is checked against ([`test_tracker.py`](tests/test_tracker.py))
- py-motmetrics: MOTA, IDF1 and ID switches against labelled tracks ([`run_tracking.py`](scripts/run_tracking.py))
- Rerun: synchronised replay of camera, radar view and range-Doppler map ([`make_replay.py`](scripts/make_replay.py))
- matplotlib: every figure, one style ([`style.mplstyle`](assets/style.mplstyle))
- ffmpeg: the demo animation at the top, encoded from rendered frames ([`make_demo.py`](scripts/make_demo.py))
- uv, ruff, pytest, GitHub Actions: locked environment, lint, 69 tests on synthetic data ([`ci.yml`](.github/workflows/ci.yml))

## Repository layout

```
configs/   radar settings, processing settings, day split
data/      download instructions only (recordings are not in git)
docs/      plan, research log, data card, decisions, experiments, learning notes, design report
matlab/    MATLAB cross-check of one frame
scripts/   download, detection, tracking, classification, evaluation, figures
src/       the radar_perception package
tests/     unit tests on synthetic frames, tracks and noise
reports/   generated tables and figures
assets/    style file, hero image, social preview
```

## Citation

If this helps your work, please cite the repository (see `CITATION.cff`) and the dataset authors listed above.

## Licence

Code: MIT. The recordings keep their own licence (CC BY 4.0, see the Data section).

**Author:** Adan Khalid
