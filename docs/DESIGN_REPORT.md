# Design report: pedestrians, cyclists and cars from one radar chip

Author: Adan Khalid. Scope: research and education; recordings from a parked radar; not a safety function.

## 1. Purpose

Turn the raw samples of a single 77 GHz radar chip (TI AWR1843, 2 transmit and 4 receive antennas) into tracked and classified road users (pedestrian, cyclist, car), and measure each stage against labelled recordings on a day the system never saw while it was being tuned.

## 2. Requirements and how each is verified

No target values were set in advance; every stage is compared with a simpler baseline on the same data.

| Requirement | Verified by | Result (file) |
| --- | --- | --- |
| Range, speed and angle computed correctly | synthetic targets recovered at the injected range, speed and angle (`tests/test_cube.py`, `tests/test_mimo.py`); conventions measured on real data (D7 to D9); independent MATLAB version of one frame (`matlab/crosscheck_frame.m`) | tests pass. On the recordings, the angle of moving objects is not verified: it lacks the TX2 correction and leans by 0.78 degrees per m/s (`reports/checks/tx_timing.csv`, D22). MATLAB run pending |
| Detector holds its design false-alarm rate | CFAR thresholds from the noise distribution, checked on simulated noise-only maps (`tests/test_cfar.py`) | tests pass |
| Labelled objects are detected | recall per class and range against labels | moving objects found, test day: OS-CFAR 0.889, CA-CFAR 0.878 (`reports/final/test_day_summary.csv`) |
| Objects keep their identity over time | MOTA, IDF1 and ID switches against labelled track IDs (py-motmetrics) | test day IDF1 0.480 against 0.325 for the baseline (same file) |
| Speeds beyond the radar's limit are recovered | tracks labelled faster than 8.11 m/s (tuning days); synthetic 10 m/s target (`tests/test_tracker.py`) | median error 1.57 m/s against 5.87 m/s for the baseline tracker, which passes on the raw wrapped speed (`reports/tracking/tuning_12seq_eps1.0/speed.csv`) |
| Each track gets the right class | macro-F1 and per-class recall per track | test day macro-F1 0.821 against 0.749 for speed alone (`reports/final/test_day_summary.csv`) |
| Tracker matches a reference implementation | one predict-and-update step on positions against Stone Soup; derivatives of the radial speed against numerical ones (`tests/test_tracker.py`) | equal to 1e-10; to 1e-6 |
| Results cannot come from tuning on the test day | split by day fixed first; settings fingerprinted before the test run (`reports/final/frozen_settings.txt`) | test day run once for the published results, and a second time for two controls that were fixed before (E18) |
| Runs on a laptop CPU | median time per frame | 22.0 ms FFTs, 193.6 ms OS-CFAR and angles (`reports/detection/tuning_12seq/summary.csv`) |

## 3. Sensor and its limits

Computed from the recorded chirp settings (`configs/radar.yaml`, `reports/data/radar_limits.csv`):

| Quantity | Value | Formula |
| --- | --- | --- |
| Range resolution | 0.223 m | c / 2B, with B = 672 MHz swept while sampling |
| Maximum range | 28.55 m | fs c / 2S (complex samples) |
| Maximum unambiguous speed | +-8.11 m/s | lambda / 4Tc, Tc = 120 us between chirps of one transmitter |
| Speed resolution | 0.0636 m/s | lambda / 2 L Tc, L = 255 chirp loops |
| Angle resolution at boresight | 14.3 degrees | 1 / (N d), 8 virtual antennas at half-wavelength spacing |

Two consequences shaped the design: cars faster than 8.11 m/s appear with the wrong speed, and two people closer than about 14 degrees apart merge into one blob.

## 4. Design

```mermaid
flowchart LR
    A[Raw frame<br/>128 x 255 x 4 x 2] --> B[Range FFT<br/>Hann, DC removed]
    B --> C[Doppler FFT<br/>Hann, 255 chirps]
    C --> D[OS-CFAR, 8 looks<br/>pfa 1e-5]
    C --> E[Angle FFT<br/>256 points]
    D --> F[Point cloud]
    E --> F
    F --> G[DBSCAN, eps 1.0 m<br/>moving points]
    G --> H[EKF tracker<br/>chi-square gate, Hungarian,<br/>5 of 8 confirm, 8 misses delete]
    H --> I[1 s windows:<br/>size, speed, micro-Doppler]
    I --> J[Random forest]
```

| Block | Choice (settings in `configs/pipeline.yaml`) | Why (decision record) |
| --- | --- | --- |
| Range and Doppler | Hann windows, mean removed per chirp, 128 and 255 points | sidelobes of a strong car would otherwise hide a pedestrian; directions and signs measured on cars (D7, D8) |
| Angle | 8 virtual antennas, TX1 first; published results without the TX2 motion-phase correction | a mistake found after version 1.0.0: the correction is needed (D22). Without it the azimuth leans by 0.78 (0.69 to 0.84) degrees per m/s |
| Detection | OS-CFAR (75th-percentile neighbour), guard 2 x 4, training 6 x 8 cells, false-alarm rate 1e-5; threshold from the Gamma(8) noise model | a strong neighbour raises CA-CFAR's threshold more than that of OS-CFAR. OS finds more moving objects on every day (0.874 against 0.844 on the test day with a moving point required) at 7 times the run time (D10, E19) |
| Own speed | RANSAC fit of still points' Doppler against angle | all recordings turned out to be parked (D12), so no motion compensation is applied |
| Clustering | DBSCAN on x-y, eps 1.0 m, at least 2 points, points faster than 0.3 m/s | eps chosen by tracking quality, not clustering scores (D13, D16); a speed-aware distance tied with plain DBSCAN (F1 0.775 against 0.773, `reports/clustering/tuning_12seq/best.csv`), so the simpler one stays |
| Tracking | constant-velocity EKF measuring x, y and radial speed; speed innovation on the circle; two candidate tracks for a fast new detection | smooth paths, and speeds beyond the limit (D15). Identities are kept no better than by a nearest-neighbour tracker with the same track rules (E18) |
| Classification | random forest on 11 window features, 30-frame windows with 60 % label agreement, majority vote per track | the micro-Doppler CNN overfit 47 training tracks in three attempts (D17, D18) |
| Scoring | track gate 1 m plus half the box diagonal; other labelled road users as ignore zones; bootstrap over recordings | fair to large objects seen at their near side, and to vehicles outside the three classes (D19, D20, D21) |

The maths of each block, the alternatives rejected and questions with short answers are in `docs/LEARNING.md` (sections 1 to 9).

## 5. Verification

- **Unit tests** on synthetic data (`tests/`, run in CI on every push): targets at known range, speed and angle; CFAR false-alarm rates on noise-only maps; a weak target next to a strong one (OS finds it, CA does not); the position part of the Kalman filter against Stone Soup; speed unwrapping of a 10 m/s target; archive reads checked against CRC-32.
- **Checks on real data** (tuning days only): range direction, speed sign and the radar-to-label frame offset (0 frames, from cars: 0.323 m median range error against 0.632 m at -3); antenna order and angle sign against labels. The TX2 motion phase was first judged against the labels, which gave the wrong answer; a check without labels replaced it (`reports/checks/tx_timing.csv`, D22).
- **Independent implementation:** `matlab/crosscheck_frame.m` recomputes the range-Doppler map of one frame in base MATLAB and prints the largest difference from the Python result; it is written but not yet run (`docs/MATLAB_CROSSCHECK.md`).

## 6. Results

Split by recording day (`configs/split.yaml`): tuning 2019-04-09 and 2019-04-30 (12 recordings), validation 2019-05-09 (5), test 2019-05-29 (5; scored once for the results below, a second time for the controls after them).

| Stage, metric | Day | Baseline | Method used | File |
| --- | --- | --- | --- | --- |
| Detection recall, moving objects | tuning | 0.982 (CA) | 0.993 (OS) | `reports/detection/tuning_12seq/summary.csv` |
| | validation | 0.963 | 0.989 | `reports/final/validation_day_d19_summary.csv` |
| | test | 0.878 [0.481, 0.981] | 0.889 [0.481, 0.994] | `reports/final/test_day_summary.csv` |
| Tracking MOTA, all objects | tuning | 0.311 (nearest neighbour) | 0.512 (Kalman with speed) | `reports/tracking/tuning_12seq_eps1.0/summary.csv` |
| | validation | 0.015 | 0.168 | `reports/final/validation_day_d19_summary.csv` |
| | test | 0.048 [-2.557, 0.674] | 0.263 [-1.739, 0.736] | `reports/final/test_day_summary.csv` |
| Tracking IDF1, all objects | tuning | 0.361 | 0.570 | `reports/tracking/tuning_12seq_eps1.0/summary.csv` |
| | validation | 0.232 | 0.279 | `reports/final/validation_day_d19_summary.csv` |
| | test | 0.325 [0.105, 0.436] | 0.480 [0.178, 0.610] | `reports/final/test_day_summary.csv` |
| Class per track, macro-F1 | validation | 0.324 (speed only) | 0.559 (random forest) | `reports/final/validation_day_d19_summary.csv` |
| | test (18 tracks) | 0.749 [0.448, 0.938] | 0.821 [0.511, 1.000] | `reports/final/test_day_summary.csv` |

Brackets are 95 % bootstrap intervals over recordings (detection, tracking) or tracks (classes). On the test day the random forest classed 3 of 3 pedestrians, 9 of 11 cyclists and 3 of 4 cars correctly (`reports/classification/test_day_final/confusion_rf_track.csv`).

Two controls, scored after the results above (second scoring of the test day; `reports/tracking/controls/`, E18):

| Test-day IDF1 | Linked frame to frame | Same, with track management | Kalman, position only | Kalman with speed |
| --- | --- | --- | --- | --- |
| No TX2 correction (published) | 0.325 | 0.475 | 0.488 | 0.480 |
| With the TX2 correction | 0.369 | 0.493 | 0.514 | 0.468 |

The gain over frame-to-frame linking comes from confirming tracks and bridging missed frames. A gain from the Kalman filter itself is not shown (+0.005 (-0.021 to +0.025) against the managed baseline). The random forest gets 15 of 18 tracks right and the speed-only tree 14, which does not separate them.

The detection rule (any point within 1 m and 10 degrees) is passed by 0.452 of the test-day objects even with points from another moment of the same recording (OS-CFAR; 0.384 for CA-CFAR, `reports/checks/scoring_chance_level.csv`), so a recall near 0.9 is less than it seems.

## 7. Where it fails, and why

- **Angles of moving objects.** The published chain lacks the TX2 correction, so azimuths lean by about 0.8 degrees per m/s: 0.7 m sideways for a cyclist at 5 m/s and 10 m range. The labels lean the same way, so the scores do not show it (D22).

- **A recording with a wrong labelled direction.** In 2019_05_29_pcms005 the labels put both objects 73 to 86 degrees to the side. The camera shows them in front, and the radar has a moving point at the labelled distance and speed for 92.5 % of the labelled positions, at -44 to -2 degrees (E19). Scored by position, only 2 of 226 count as found, and MOTA is -3.42. Kept in the headline; without it (decided after seeing the result) the test day gives OS-CFAR recall 0.977, MOTA 0.592 and IDF1 0.570 (`reports/final/test_day_without_2019_05_29_pcms005_summary.csv`).
- **Parked cars and standing people.** Only points faster than 0.3 m/s are tracked, so labelled objects that never move count as misses. Two validation recordings are mostly parked cars.
- **Labels that skip frames or jump.** On the validation day labels are missing for over 1,000 frames inside tracks in two recordings, so correct tracks there count as false; some labelled speeds are physically impossible (`docs/DATA_CARD.md`, "Found while scoring").
- **Cyclists called pedestrians.** The most common class error on the test day (2 of 11 cyclists), as on the validation day; a likely reason is that a slow cyclist and a walker are similar in size and speed, the two features the forest leans on most.
- **Speed.** OS-CFAR plus angles takes about 0.19 s per frame on the laptop CPU, so the pipeline does not run at the radar's 30 frames per second.

## 8. Limitations and next steps

Parked radar only; 28.55 m range and +-8.11 m/s speed limit; about 14 degree angle resolution; camera-derived labels; 18 test tracks for classification. Next: a faster order-statistic filter, an interacting-multiple-model tracker for turning cars, pre-training the micro-Doppler network on a larger dataset, and recordings from a moving car with odometry.

## 9. Traceability

Every number above is read from a file in `reports/`, written by a script in `scripts/`. The full sequence of commands is in `docs/PROJECT_PLAN.md` ("Reproducing the results"); each experiment, with its settings and files, is in `docs/EXPERIMENTS.md`, and each decision in `docs/DECISIONS.md`.
