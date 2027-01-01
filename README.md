# Pedestrians, cyclists and cars from one radar chip

**Raw 77 GHz signals from a TI AWR1843 radar board, turned into tracked and classified road users, and scored on a recording day kept out of all tuning: identities kept over time (IDF1) 0.48, against 0.33 when objects are only linked from one frame to the next.**

![Python](https://img.shields.io/badge/python-3.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![CI](https://github.com/Adan-Khalid/radar-perception-tracking/actions/workflows/ci.yml/badge.svg)
![Data](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey)

<p align="center">
  <img src="assets/demo.gif" alt="Ten-second animation. Left: camera view of a parking lot where a pedestrian and a cyclist move about. Middle: the radar's bird's-eye view, where one track with a short trail follows each of them at or near their labelled boxes, 7 to 15 m ahead. Right: the range-Doppler map, with the two moving returns changing range and speed." width="860">
</p>
<p align="center"><em>Ten seconds of a held-out test-day recording, in real time. The tracks come from the radar alone; the camera is only there for reference (<code>scripts/make_demo.py</code>).</em></p>

## In plain words

Many new cars carry a small radar chip. It keeps working in the dark, in rain and against the sun, where cameras struggle. But a radar does not give a picture: every 33 ms it gives a block of raw numbers. I took real recordings from a TI radar chip on campus streets and parking lots and built the whole chain in Python: turn the raw numbers into distance, speed and direction; find what is really there; group the points into objects; follow each object over time; and decide whether it is a pedestrian, a cyclist or a car. Every step is checked against the people and vehicles labelled in the recordings, and the final numbers come from a recording day that was kept aside until the end.

## Results at a glance

Held-out test day (2019-05-29, 5 recordings), settings frozen beforehand. Brackets: 95 % intervals over recordings (detection, tracking) or tracks (classes).

| What is measured | Baseline | This project | Source |
| --- | --- | --- | --- |
| Moving people and vehicles detected (any radar point within 1 m and 10 degrees) | 0.878 (CA-CFAR) | **0.889** [0.481, 0.994] (OS-CFAR) | `reports/final/test_day_summary.csv` |
| The same, but a moving point is required | 0.844 | 0.874 | `reports/checks/scoring_chance_level.csv` |
| Identities kept over time (IDF1) | 0.325 (linked frame to frame, no track management) | **0.480** [0.178, 0.610] (Kalman tracker) | `reports/final/test_day_summary.csv` |
| The same, against a baseline with the same track management | 0.475 | 0.480 | `reports/tracking/controls/summary.csv` |
| Tracking accuracy (MOTA) | 0.048 (linked frame to frame) | **0.263** [-1.739, 0.736] | `reports/final/test_day_summary.csv` |
| Pedestrian, cyclist or car, 18 tracks (macro-F1) | 0.749 (speed only, 14 tracks right) | 0.821 [0.511, 1.000] (random forest, 15 tracks right) | same |

**What these numbers show, and what they do not.** The detection rule is easy: points from a moment 5 or 10 s away in the same recording pass it for 0.452 of the objects (OS-CFAR; 0.384 for CA-CFAR). The tracker keeps identities better than linking objects from one frame to the next: IDF1 +0.156 (+0.073 to +0.191), better in 4 of 5 recordings (95 % interval from resampling recordings). Almost all of that comes from confirming tracks and bridging missed frames, not from the Kalman filter: a nearest-neighbour tracker with the same two rules reaches 0.475, with fewer identity switches (28 against 85) and a MOTA of 0.246 against 0.263 (`reports/tracking/controls/summary.csv`). What the filter adds is smoother paths and a speed estimate. One more correct track out of 18 does not show that the random forest is better than speed alone, and the 18 tracks belong to at most 14 different objects (the four car tracks are two cars; `reports/checks/scoring_class_tracks.csv`). The angles behind all these results lack [a correction they should have had](#the-two-transmitter-correction).

The intervals are wide mainly because of one recording, 2019_05_29_pcms005, whose labels point in the wrong direction. They place a truck (labelled as a car) and a cyclist 73 to 86 degrees to the side, while the camera shows both in front. The radar does see them: for 92.5 % of these labelled positions a moving point has the labelled distance and speed (1.0 % by chance), at azimuths from -44 to -2 degrees (`reports/checks/scoring_label_match.csv`). They still count as misses in the table. Leaving that recording out (decided after seeing the result, so shown separately): 0.977 of moving objects detected, IDF1 0.570 against 0.397, MOTA 0.592 against 0.473 (`reports/final/test_day_without_2019_05_29_pcms005_summary.csv`).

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

Each frame is turned into distance and speed with two FFTs, and into direction with a third FFT across the 8 virtual antennas that two transmitters and four receivers form. OS-CFAR (an ordered-statistic detector) finds what stands out from its own neighbourhood, so a strong echo raises the threshold for its neighbours less than with cell averaging. Moving detections are grouped with DBSCAN and followed by a constant-velocity Kalman filter that also uses each object's measured speed; because speeds above 8.11 m/s wrap around, the speed is compared on a circle, and a new fast detection starts two candidate tracks so the true speed can win. Each track is then classified from its size, speed and micro-Doppler (the extra speeds of swinging legs and turning wheels). The maths and the design choices are in [docs/LEARNING.md](docs/LEARNING.md); the engineering write-up is [docs/DESIGN_REPORT.md](docs/DESIGN_REPORT.md).

## What I did

**1. Read the chip's limits from its settings.** 0.223 m range resolution, 28.55 m maximum range, +-8.11 m/s before speed wraps, about 14.3 degrees angle resolution (`reports/data/radar_limits.csv`; `tests/test_radar_config.py` checks them against hand calculation and the values quoted in the dataset paper).

**2. Turned raw samples into distance and speed, and checked the conventions on real data** instead of assuming them: range direction, speed sign and the frame alignment of radar and labels (cars pinned it to 0 frames).

<p align="center"><img src="reports/figures/frame_chain_2019_04_30_mlms000_89.png" alt="Four panels: camera frame with a car, a pedestrian and a cyclist; raw I and Q samples of one chirp; range profile with markers at the labelled ranges of the three objects; range-Doppler map with the pedestrian and cyclist near zero speed and the car moving away near the right edge of the speed axis." width="720"></p>
<p align="center"><em>One frame through the chain: the range peaks line up with the labelled pedestrian, cyclist and car, and the car moving away sits near the edge of the speed axis.</em></p>

**3. Found direction with the 8-antenna array.** An FFT across the 8 virtual antennas gives the direction of every detection. Version 1.0.0 drew a wrong conclusion here; [the two-transmitter correction](#the-two-transmitter-correction) explains what was wrong and how it was found.

**4. Detected with CFAR, with thresholds from the noise model.** Each cell sums 8 antenna channels, so its noise follows a Gamma(8) law; the cell-averaging threshold is an F-distribution quantile and the ordered-statistic one an integral over a Beta distribution, both checked on simulated noise (`tests/test_cfar.py`). OS-CFAR finds more moving objects than CA-CFAR on every day, also when a moving point is required (0.969 against 0.945 on the tuning days, `reports/checks/scoring_chance_level.csv`), for more points per frame and about 7 times the run time. The dip for cyclists at 10 to 15 m in the figure is not a loss of CA-CFAR. OS-CFAR passes the scoring gate in 94 frames where CA-CFAR does not, but in 84 of them only through a point that stands still, and in 85 CA-CFAR has a moving point near the cyclist, just outside the gate (`reports/checks/scoring_cyclists_os_ca.csv`).

<p align="center"><img src="reports/figures/detection_recall_vs_range.png" alt="Share of labelled pedestrians, cyclists and cars found against range for CA-CFAR and OS-CFAR; CA-CFAR shows 0.855 for cyclists at 10 to 15 m, which the text explains." width="720"></p>
<p align="center"><em>Detection against range on the twelve tuning recordings.</em></p>

**5. Grouped points and followed them.** DBSCAN on moving points (the cluster size chosen by tracking quality, not clustering scores), then a Kalman filter with chi-square gating, Hungarian assignment and track confirmation; one predict-and-update step on positions equals Stone Soup's to 1e-10, and the radial-speed part is checked against numerical derivatives (`tests/test_tracker.py`).

<p align="center"><img src="reports/figures/tracks_2019_05_29_mlms006.png" alt="Three bird's-eye views with the same labelled paths of pedestrians, cyclists and a car. Left: linked frame to frame, 55 short jagged tracks. Middle: the same with track management, 15 long but jagged tracks. Right: the Kalman tracker, 16 long and smooth tracks." width="720"></p>
<p align="center"><em>A test-day recording. Confirming tracks and bridging missed frames cuts 55 track IDs to 15; the Kalman filter then makes the paths smooth (16 IDs). The 28 label IDs are not 28 road users: at most three are labelled at the same time, one of each class, and the labels often give the same person a new ID (<code>reports/checks/scoring_label_ids.csv</code>).</em></p>

**6. Told pedestrians, cyclists and cars apart.** Each track's beamformed micro-Doppler is cut into 1 s windows; a random forest classifies them from size, speed and Doppler features. A CNN on the micro-Doppler images was tried three ways and had a lower macro-F1 on the validation day each time; 47 training tracks are most likely too few for it (logged in `docs/EXPERIMENTS.md`, E13 to E15).

<p align="center"><img src="reports/classification/test_day_final/micro_doppler_signatures.png" alt="One second of micro-Doppler for a pedestrian, a cyclist and a car: time on the horizontal axis, radial speed on the vertical." width="640"></p>
<p align="center"><em>One second of micro-Doppler per class on the test day: for each class, the window the random forest is most sure of.</em></p>

**7. Scored it on a day it never saw**, with the settings fingerprinted first (`reports/final/frozen_settings.txt`).

<p align="center"><img src="reports/figures/results_test_day.png" alt="Dots with 95 percent interval bars for the baseline and the method used: detection recall, tracking MOTA and IDF1, and classification macro-F1 on the test day." width="760"></p>
<p align="center"><em>Baseline against the method used, at each stage, on the test day.</em></p>

## Results

All runs use `configs/pipeline.yaml` (and `configs/radar.yaml`, `configs/split.yaml`). Days are never mixed: tuning on 2019-04-09 and 2019-04-30 (12 recordings), choices checked on 2019-05-09 (5), test on 2019-05-29 (5).

| Stage, metric | Day | Baseline | This project | File |
| --- | --- | --- | --- | --- |
| Detection, moving objects found | tuning | 0.982 (CA) | 0.993 (OS) | `reports/detection/tuning_12seq/summary.csv` |
| | validation | 0.963 | 0.989 | `reports/final/validation_day_d19_summary.csv` |
| | test | 0.878 | 0.889 | `reports/final/test_day_summary.csv` |
| Tracking MOTA / IDF1, all objects | tuning | 0.311 / 0.361 (linked frame to frame) | 0.512 / 0.570 (Kalman with speed) | `reports/tracking/tuning_12seq_eps1.0/summary.csv` |
| | validation | 0.015 / 0.232 | 0.168 / 0.279 | `reports/final/validation_day_d19_summary.csv` |
| | test | 0.048 / 0.325 | 0.263 / 0.480 | `reports/final/test_day_summary.csv` |
| Class per track, macro-F1 | validation | 0.324 (speed only) | 0.559 (random forest) | `reports/final/validation_day_d19_summary.csv` |
| | test | 0.749 | 0.821 | `reports/final/test_day_summary.csv` |

- **Speed beyond the limit:** labelled speeds above the limit are noisy (on the tuning days 154 of 247 have a radar point at the matching wrapped speed, `reports/checks/scoring_speeds_beyond_limit.csv`), so these medians are only a rough guide. On the tuning days, tracks labelled faster than 8.11 m/s are within 1.57 m/s of the labelled speed (median), against 5.87 m/s for the baseline tracker, which passes on the raw wrapped speed (`reports/tracking/tuning_12seq_eps1.0/speed.csv`, 218 and 234 matched frames); a synthetic 10 m/s target shown at -6.2 m/s is tracked at +10 m/s (`tests/test_tracker.py`). On the test day, the labelled speeds above the limit turned out to be jumps in the labels, so that day has no genuinely fast objects to check (`docs/EXPERIMENTS.md`, E17).
- **Moving objects only:** without the labelled objects that stand still, test-day MOTA is -0.041 and IDF1 0.436 for the Kalman tracker, against -0.388 and 0.297 for frame-to-frame linking (`reports/final/test_day_summary.csv`). A MOTA below zero means more errors than labelled positions, here mostly from the recording with the wrong labelled direction.
- **Run time on the laptop CPU (median per frame):** 22.0 ms for the FFTs, 193.6 ms for OS-CFAR and angles, 26.6 ms with CA-CFAR instead (`reports/detection/tuning_12seq/summary.csv`).
- **Why the validation day scores lower:** it is the busiest day, two of its recordings are full of labelled cars that never move (this pipeline follows moving objects), and its labels skip many frames inside tracks (`docs/EXPERIMENTS.md`, E16).

## The two-transmitter correction

The second transmitter fires 60 us after the first. An object that moves in between returns the second echo with an extra phase, which bends the angle measured with all 8 virtual antennas. The textbook correction removes that phase.

Version 1.0.0 left the correction out, because the angles agreed better with the labels without it, and said that the published samples must have been corrected already. That was wrong. The dataset authors' own paper ([RAMP-CNN](https://arxiv.org/abs/2011.08981)) applies the correction before its angle FFT, and two checks that need no labels show that the recordings need it:

- The phase jump between the two transmitters grows with speed just as motion predicts: slope 1.01 (0.93 to 1.05) on the tuning days and 0.99 (0.89 to 1.10) on the test day, where 1 means the phase is there and 0 means it was removed.
- The four receivers of one transmitter hear the same pulse, so an angle from them alone is coarser but cannot contain the extra phase. Against it, each azimuth drifts with an object's speed like this (degrees per m/s, 0 is right; 95 % intervals from resampling recordings):

| Azimuth | Tuning days | Test day |
| --- | --- | --- |
| 8 antennas, no correction (all results on this page) | 0.78 (0.69 to 0.84) | 0.76 (0.58 to 0.81) |
| 8 antennas, with the correction | 0.07 (-0.01 to 0.12) | 0.04 (-0.12 to 0.09) |
| Dataset labels | 0.71 (0.47 to 0.81) | 0.69 (0.53 to 0.92) |

<p align="center"><img src="reports/figures/tx_timing.png" alt="Left: phase jump between the transmitters against the phase expected from the measured speed; the measured points of the tuning days and the test day lie on the rising line for a motion phase that is present, not on the flat line for one that was removed. Right: azimuth minus the one-transmitter azimuth against speed on the tuning days; the uncorrected angle and the labels rise together, the corrected angle stays flat." width="860"></p>
<p align="center"><em>Left: the motion phase is in the recordings. Right: the labels lean the same way as the uncorrected radar angle, so they cannot judge the correction. A constant difference of 2 to 3.5 degrees between the 8-antenna and the one-transmitter angle stays at every speed; these recordings cannot show which of the two is right there.</em></p>

**What it means for the results.** The bend is small for walking people and grows with speed: about 4 degrees at 5 m/s, or 0.7 m sideways at 10 m range. Tracks here are scored against labels that lean the same way, so the scores do not reveal the error. To see whether the comparison depends on it, the trackers were scored a second time with the correction on, on the same days and with the same settings (the correction alone, without the test for wrapped speeds that `tdm_correction: true` also turns on):

| Test-day IDF1 | Linked frame to frame | Same, with track management | Kalman, position only | Kalman with speed |
| --- | --- | --- | --- | --- |
| No correction (published) | 0.325 | 0.475 | 0.488 | 0.480 |
| With the correction | 0.369 | 0.493 | 0.514 | 0.468 |

The tracker's lead over frame-to-frame linking stays: +0.156 (+0.073 to +0.191) without and +0.099 (+0.041 to +0.117) with the correction. Its lead over the managed baseline is not shown in either case: +0.005 (-0.021 to +0.025) and -0.025 (-0.074 to +0.008). Using radial speed in the filter did not help on the test day, and with the correction it scored lower than positions alone (-0.046 (-0.067 to -0.001)); why is not known yet. The shipped settings still leave the correction off, so that they reproduce the results on this page. Sources: `reports/checks/tx_timing.csv`, `reports/tracking/controls/`; scripts: `scripts/check_tx_timing.py`, `scripts/score_controls.py`; decision D22 in [docs/DECISIONS.md](docs/DECISIONS.md).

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

- Splitting by day does not guarantee new places: a parking lot that looks the same appears on tuning and test days.
- All recordings are from a parked radar (own speed measured on all 22, `reports/checks/ego_speed_by_sequence.csv`); the own-speed estimator is tested on synthetic driving scenes only.
- Range up to 28.55 m, speed wraps at +-8.11 m/s, about 14 degrees angle resolution: two people side by side merge for a while.
- Only points moving faster than 0.3 m/s are grouped and tracked, so a person standing still or a parked car is detected but not followed.
- The angles behind the published results lack the [two-transmitter correction](#the-two-transmitter-correction): they lean by about 0.8 degrees per m/s of radial speed.
- The labels are not an independent angle reference, because they lean the same way. They also jump in places, skip frames, give one road user several IDs (48 IDs on the test day, with at most three objects labelled at a time, which lowers IDF1 for every tracker), and point in a wrong direction in one test recording.
- Few tracks for classification (18 on the test day; tracks that follow nothing labelled cannot be scored), so the class scores have wide intervals and no classifier can be called better than another.
- OS-CFAR and angles take about 0.19 s per frame on a laptop CPU, so the pipeline runs at under 5 frames per second, not the radar's 30.
- An independent MATLAB version of the first steps ([`crosscheck_frame.m`](matlab/crosscheck_frame.m)) is included but has not been run yet; its comparison will be added to `reports/` when it has.
- Research and education use only; nothing here is a safety function.
- **Next:** pre-train the micro-Doppler network on a larger dataset, a faster order-statistic filter, an interacting-multiple-model tracker for cars that turn, and recordings from a moving car.

## Tool experience summary

- NumPy and SciPy: range, Doppler and angle FFTs, CFAR thresholds from F and Beta distributions, Kalman filter and Hungarian assignment ([`cube.py`](src/radar_perception/cube.py), [`cfar.py`](src/radar_perception/cfar.py), [`tracker.py`](src/radar_perception/tracker.py))
- scikit-learn: DBSCAN with a hand-built distance, random forest and decision-tree classifiers ([`cluster.py`](src/radar_perception/cluster.py), [`train_classifier.py`](scripts/train_classifier.py))
- PyTorch: a micro-Doppler CNN, tried and reported as not better ([`train_classifier.py`](scripts/train_classifier.py))
- Stone Soup: reference Kalman filter that the position part of my tracker is checked against ([`test_tracker.py`](tests/test_tracker.py))
- py-motmetrics: MOTA, IDF1 and ID switches against labelled tracks ([`run_tracking.py`](scripts/run_tracking.py))
- Rerun: synchronised replay of camera, radar view and range-Doppler map ([`make_replay.py`](scripts/make_replay.py))
- matplotlib: every figure, one style ([`style.mplstyle`](assets/style.mplstyle))
- ffmpeg: the demo animation at the top, encoded from rendered frames ([`make_demo.py`](scripts/make_demo.py))
- uv, ruff, pytest, GitHub Actions: locked environment, lint, 83 tests on synthetic data ([`ci.yml`](.github/workflows/ci.yml))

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

Code: MIT. The recordings, and the camera images and radar pictures made from them, keep the dataset's licence (CC BY 4.0, Gao et al., see the Data section).

**Author:** Adan Khalid
