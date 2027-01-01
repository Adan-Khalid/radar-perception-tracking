# Decisions

Newest last. Each entry: what was decided, why, and what else was considered.

## D1 (2026-11-16): Python main pipeline, MATLAB for an independent cross-check

The signal chain, tracker and evaluation are written in Python. One frame is processed again in MATLAB Online (free tier) as an independent check of the FFT chain.

Why: the recordings are 26.1 GB unpacked, while the free MATLAB Online tier has 5 GB of storage, 15-minute runs and no Radar, Phased Array or Sensor Fusion and Tracking toolbox. Waiting for a licence would block the project.

Considered: building the tracker in MATLAB Sensor Fusion and Tracking Toolbox (`trackerGNN`, `trackerJPDA`, `trackCLEARMetrics`). Kept as an optional comparison if a licence becomes available.

## D2 (2026-11-16): fetch only the needed parts of the archive

The archive is one 15.8 GB zip. `scripts/download_sequences.py` reads the zip's directory over HTTP range requests and downloads only the requested entries, in as few contiguous byte spans as possible (one span per sequence folder in practice). Every file is checked against the CRC-32 stored in the zip, and its SHA-256 is listed in `data/raw/<sequence>/manifest_*.csv`. Each download adds a line to `reports/data/downloads.csv`.

Why: label files of all 22 sequences cost 3.1 MB instead of 15.8 GB, and sequences can be added one at a time as disk space and need allow.

Considered: downloading the whole zip (15.8 GB plus 26.1 GB unpacked at once); the IEEE DataPort copy (needs a subscription).

## D3 (2026-11-16): split by recording day kept as planned

`configs/split.yaml`: tune on 2019-04-09 and 2019-04-30, validate on 2019-05-09, test once on 2019-05-29. The label counts (`reports/data/label_counts_by_day.csv`) show all three main classes on every day, so the rule for changing the split did not trigger.

Labelled tracks per day (pedestrian / cyclist / car): 2019-04-09: 32 / 1 / 2; 2019-04-30: 21 / 18 / 28; 2019-05-09: 50 / 50 / 94; 2019-05-29: 14 / 26 / 8.

Consequence: the test day has only 8 car tracks, so car results on it are reported with their track count and a confidence interval, never as a single headline number.

Considered: testing on 2019-05-09 instead (more objects, up to 12 in one frame), rejected because that day also has the noisiest labels (IDs that change class, IDs repeated within a frame, heavily fragmented tracks; see D5). Leave-one-day-out cross-validation stays an option for the classifier, reported separately from the single test-day run if used.

## D4 (2026-11-16): first two development sequences

`2019_04_09_pms1000` (one pedestrian at a time, 3 tracks, clean labels) for the first signal-chain checks, and `2019_04_30_mlms000` (pedestrians, cyclists and cars, up to 3 objects per frame) for the first mixed scene. Both are tuning-day sequences. 1.48 GB packed, 2.46 GB unpacked.

## D5 (2026-11-16): label issues found; handling rules decided later on tuning days only

Found by `scripts/check_labels.py` (`reports/data/label_checks.csv`):
- class code 1 appears in 2019_05_09_bm1s007 and 2019_05_09_mlms003; it is not in the published label map, and its box size matches the cyclist template;
- some IDs change class within a sequence (2019_05_09_bm1s007, 2019_05_09_mlms003);
- some IDs appear twice in the same frame (2019_04_30_mlms000, 2019_04_30_mlms001, 2019_05_09_bm1s007, 2019_05_09_cm1s003, 2019_05_09_mlms003, 2019_05_29_pbms007);
- box sizes are fixed per class (pedestrian 0.7 x 0.7 m, cyclist 0.6 x 1.7 m, car 1.8 x 4.5 m, motorbike 0.8 x 2 m, truck 2.6 x 15 m, sometimes with width and length swapped), so boxes carry class and orientation, not measured size;
- three sequences are mostly empty (2019_04_30_cm1s000: 808 of 896 label files empty; 2019_05_29_cm1s014: 760; 2019_05_29_pcms005: 693).

Rules for evaluation (for example how to treat duplicates and class code 1) are written before tracking metrics are computed, using tuning days only, and logged here.

## D6 (2026-11-17): one figure style, neutral maps, class colours with shapes

All figures use `assets/style.mplstyle` (off-white background so PNGs read on light and dark pages, recessive grid). Radar maps use a single neutral ink ramp (light = weak, dark = strong) so class markers stand out on them. Classes use three colours checked with a colour-blindness validator (all pairs pass; the teal is below 3:1 contrast on white), so each class also has its own marker shape (pedestrian circle, cyclist triangle, car square) and a text label. matplotlib was added to the environment for this step.

## D7 (2026-11-17): range direction, speed sign and frame offset measured on real data

`scripts/check_sync.py` on 2019_04_09_pms1000 (one walking pedestrian, 893 single-object label frames):
- range direction: normal bin order (median error 0.211 m) against mirrored (13.4 m), so `range.flip: false`;
- speed sign: radar speed against labelled range rate, correlation +0.73 over 706 frames, signs agree in 79.5 %, so `doppler.sign: 1` (positive = moving away);
- frame offset: smallest median range error at label frame = radar frame - 3 (0.211 m; 96.5 % of frames within 0.5 m), against 0.216 m and 92.9 % at offset 0. The minimum is shallow because a pedestrian moves about 4 cm per frame, so the offset is uncertain by about +-2 frames. `frame_alignment.label_frame_offset: -3`, to be rechecked on cyclists and cars.
- The radar range is shorter than the labelled range by 0.18 m (median). This is consistent with the radar seeing the front of the person while the label marks the box centre, but that is not proven.

Files: `reports/checks/sync_2019_04_09_pms1000.csv`, `reports/checks/sync_summary.csv`, `reports/figures/range_time_2019_04_09_pms1000.png`.

## D8 (2026-11-17): frame offset corrected from -3 to 0

D7 set label frame = radar frame - 3 from one slow pedestrian, with a shallow minimum. `scripts/check_offset.py` then used every labelled object moving faster than 1 m/s in both development sequences, matched to the nearest radar range peak (`reports/checks/offset_by_class.csv`). Cars give a sharp minimum: median range error 0.323 m at offset 0 and 0.339 m at -1, against 0.632 m at -3 and 0.97 m at -5 (220 car objects). Pedestrians (0.190 m at 0) and all moving objects together (0.229 m at 0) agree. `frame_alignment.label_frame_offset` is now 0; the residual uncertainty is about one frame (33 ms).

Open question: cyclists are about 1.1 m from the nearest radar peak at every offset (294 objects), so their labels or their radar returns differ in a way not yet understood. To look at in the detection step.

## D9 (2026-11-17): array order, angle sign, and no TX2 motion-phase correction on this recording

**The part about the motion phase is wrong and is replaced by D22.** The labels it relies on lean the same way as the uncorrected angle. Kept as written, to show how the mistake was made.

`scripts/check_angle.py` on 2,065 moving labelled objects (`reports/checks/angle_summary.csv`, `angle_vs_speed.csv`, `speed_wrap.csv`; figure `reports/figures/angle_error_vs_speed.png`):
- virtual order TX1 first and positive angle = positive x: best of all combinations, and the order matches the dataset's own array diagram (`docs/mimo.png` in the dataset repository);
- no correction: median angle error 1.08 degrees, bias +0.17 degrees, 92.2 % within 5 degrees; 1.27 degrees for objects at 3 m/s and above;
- textbook correction (TX2 delayed by one chirp): 1.74 degrees overall and 4.02 degrees (bias +3.50) at 3 m/s and above; with the other transmitter assumed late, the bias flips to -2.71 degrees. Binned by speed, the corrected error grows by 0.7 to 0.9 degrees per m/s, matching synthetic frames from which the motion phase was already removed.

Decision: `angle.tdm_correction: false` for this recording. The dataset's frame diagram shows TX1 and TX2 taking turns, so the most likely reason is that the published samples were already corrected, but the authors do not say so and this stays unproven. Because the angle test cannot see wrapped speeds without the motion phase, speed unwrapping is done by the tracker. The 6 to 7 m/s bin (16 objects, median error about -13 degrees with no correction) is left out of the figure (under 30 objects) but kept in the CSV; it is not yet explained.

## D10 (2026-11-17): CFAR settings, OS as the working detector for now

Window: guard 2 range and 4 Doppler cells each side, training 6 and 8 beyond (N = 380), design false-alarm probability 1e-5 per cell, threshold factors from the Gamma(8) noise model (tested by Monte Carlo and, for OS, against the exact exponential formula). The guard covers the Hann main lobe and a person's size in range, and part of their micro-Doppler spread in speed.

On the two development sequences (E1, E2) OS-CFAR finds every labelled object and CA-CFAR 99.5 %, but OS returns 24 % more points and takes about 200 ms per frame against 28 ms. OS stays the working detector because missed objects cannot be recovered later, while extra points can be removed by clustering and tracking. The choice is revisited on the validation day, and OS run time is a known cost (a faster order-statistic filter is possible later).

Gates for scoring (1.0 m, 10 degrees) were set in the config before the runs, from the range and angle checks on real data (median range error 0.2 to 0.3 m, median angle error about 1 degree, 96 % within 10 degrees).

## D11 (2026-11-17): the cyclist range question from D8 is closed

With detections matched in range and angle together, cyclists sit 0.004 m (median signed) from their labelled range and 99.5 % are within 0.5 m (OS; `reports/detection/dev_2seq/range_offset_by_class.csv`). The 1.1 m in D8 came from matching each label to the nearest moving-energy peak in range only, which in the mixed scene often belongs to another object. No label offset is needed for cyclists.

## D12 (2026-11-17): both development sequences are from a parked radar

`scripts/check_egomotion.py` (RANSAC fit of the still-world Doppler curve, OS-CFAR points): own speed 0.000 m/s median in both sequences, 95th percentile 0.025 m/s (2019_04_09_pms1000) and 0.034 m/s (2019_04_30_mlms000). No motion compensation is applied. The same check runs on every new sequence; the plan's ego-motion step is kept only if a moving recording turns up.

## D13 (2026-11-17): plain DBSCAN, eps 0.75 m, at least 2 points, moving points only

From E3 and E4: plain DBSCAN on (x, y) with eps 0.75 m and min_samples 2 has the best F1 (0.757) on the tuning sequences so far; the speed-aware distance ties at a small weight and loses at larger ones. Between eps values, 0.75 m is kept over 1.0 m because it merges fewer objects (3.9 % against 5.5 %) at the cost of more splits (19.8 % against 13.2 %): a split leaves extra pieces that the tracker can ignore, while a merge loses an object. Only moving points are clustered; standing people are still found 80 % of the time through small body motion. The grid is rerun on all tuning-day sequences once their point clouds exist.

## D14 (2026-11-18): labelled IDs repeated within a frame keep their first row

py-motmetrics needs one row per ID and frame. Where a labelled ID appears twice in a frame (six sequences, D5), the first row is kept. Class code 1 (two validation-day sequences) is outside the three main classes and is left out of the ground truth, like motorbikes, buses and trucks.

## D15 (2026-11-18): tracker settings and the speed-alias start

Constant-velocity Kalman filter with radial speed in the measurement (extended Kalman update, circular speed innovation), white-acceleration noise q = 2 (m/s^2)^2/Hz, chi-square gate at 99 %, global nearest-neighbour assignment, confirmation after 5 hits in the first 8 frames, deletion after 8 missed frames, and tracks reported only in frames where they were updated (E7, E8). A new detection faster than 4 m/s also starts a tentative track at its speed alias, because a track started from a wrapped speed points the wrong way and its own detections then fall outside the gate (found by `tests/test_tracker.py::test_tracker_unwraps_a_speed_beyond_the_limit`, which failed before this rule). The filter's predict and update steps match Stone Soup 1.9.1 to 1e-10 in a test (position-only case, 25 frames per second so timestamps are exact in microseconds).

Open question: on the left of the scene in 2019_04_30_mlms000, cyclists labelled at x of about -8 to -10 m are tracked 1 to 2 m closer to the centre (`reports/figures/tracks_2019_04_30_mlms000.png`); an angle bias at wide angles or a label offset. To check on all tuning sequences.

## D16 (2026-11-18): clustering eps 1.0 m, chosen by tracking quality on all tuning sequences

On all 12 tuning-day sequences the clustering F1 alone favours eps 1.5 m (E10), but the measure that matters is the tracker's: with eps 1.0 m the Kalman tracker with speed has the best MOTA (0.512) and IDF1 (0.570) and the fewest ID switches (163), against 0.497 / 0.539 / 215 at 0.75 m and 0.509 / 0.557 / 173 at 1.5 m (E11). `clustering.eps_m` is now 1.0; D13's 0.75 m came from two sequences only. The speed-aware distance still only ties (E10) and stays off.

The other step-6 to step-8 choices hold on all 12 sequences: OS-CFAR (D10) finds more objects than CA (the cyclists at 10 to 15 m, 94.9 % against 85.5 %, were first read as masking; E19 shows that this gap comes from the scoring gate), and every tuning-day sequence is from a parked radar (own speed 95th percentile at most 0.141 m/s, `reports/checks/ego_speed_by_sequence.csv`), so D12 extends to all of them.

## D17 (2026-11-18): how tracks become classification examples

A classification example is a 1 s window (30 frames) of one confirmed track, taken every 10 frames, labelled with the class of the labelled object the track matched in at least 60 % of those frames; windows without such a majority are left out. Training uses the tuning days only, model comparison the validation day, and the test day stays untouched. Scores are given per window and per track (a track's class is the mean of its windows' probabilities), because neighbouring windows of one track are not independent. The random forest (E12) is the working classifier for now; the CNN (E13) is kept as an experiment until it beats it on the validation day.

## D18 (2026-11-18): the random forest stays the classifier; the micro-Doppler CNN is parked

Three CNN runs (E13 peak scaling, E14 noise-floor scaling, E15 early stopping on a held-out tuning day) all score below the random forest on the validation day (window macro-F1 0.497, 0.415 and 0.176 against 0.637), and each collapses towards one class. The cause is data, not the network: 47 training tracks (10 cyclists), overlapping windows that are near copies, and tuning days whose class mixes differ so much that one cannot validate the other. The CNN code stays in `scripts/train_classifier.py` for a later attempt with more training tracks (for example pre-training on a larger micro-Doppler dataset, or simulated micro-Doppler); the README will report it as tried and not better, not hide it.

## D19 (2026-11-18): labelled road users outside the three classes are ignore zones when scoring tracks

Found during the validation-day rehearsal, before the test day was scored: motorbikes, buses, trucks and class code 1 are left out of the ground truth (D14), so a correct track on one of them was counted as a false track. They are now ignore zones in both scoring views: a track within such an object's gate, and not within any pedestrian, cyclist or car gate, counts neither way. This is the usual treatment of "distractor" classes in multi-object tracking benchmarks. It changes only scoring: the tuning-day results are identical (no such objects there; checked column by column, `reports/tracking/tuning_12seq_d19_check/`), and on the validation day it moved MOTA by less than 0.01 (`validation_day` against `validation_day_d19`).

## D20 (2026-11-18): the final run, fixed before the test day is touched

- Settings fingerprint: `reports/final/frozen_settings.txt` (SHA-256 of all configs, package source and the final-run scripts), written before any test-day number existed.
- Detection, clustering and tracking run on the test day with the frozen settings; nothing is tuned on it.
- The final classifier is the random forest (D18), retrained on the tuning and validation days together and scored once on the test day (`train_classifier.py --final --no-cnn`), next to a speed-only baseline (a depth-2 decision tree on mean ground speed).
- Headline numbers come with 95 % bootstrap intervals over sequences (detection, tracking) or tracks (classification), from `scripts/summarise_final.py`.
- If a bug turns up after the test-day run, the fix and the rerun are logged here, with both results.

## D21 (2026-11-18): how the test-day result is reported

The headline is the pre-declared run on all five test sequences (E17), wide intervals included. The analysis without 2019_05_29_pcms005 is reported next to it, marked as post hoc, with the reason (its labelled objects sit at 73 to 86 degrees azimuth; as E19 found later, this labelled direction is wrong and the radar's moving returns at about -25 degrees are these very objects). After the test-day run, `scripts/summarise_final.py` gained only a `--exclude-sequences` option for that post-hoc table; rerunning the headline summary with the edited script gives a byte-identical file. No pipeline setting was changed after the test day was scored.

## D22 (2027-01-01): the TX2 motion phase is in the recordings; D9 was wrong

D9 judged the correction by the labelled azimuth and concluded that the samples had already been corrected. `scripts/check_tx_timing.py` tests this without labels, on every cached point (`reports/checks/tx_timing.csv`, figure `reports/figures/tx_timing.png`):

- the phase jump between the two transmitters follows the phase expected from the measured Doppler with slope 1.01 (0.93 to 1.05) on the tuning days, 1.09 (1.02 to 1.34) on the validation day and 0.99 (0.89 to 1.10) on the test day (0 would mean removed, 1 means present);
- against the angle from one transmitter, which cannot contain the motion phase, the uncorrected azimuth drifts by 0.78 (0.69 to 0.84) degrees per m/s on the tuning days, the corrected azimuth by 0.07 (-0.01 to 0.12), and the labels by 0.71 (0.47 to 0.81). The labels carry the same lean as the uncorrected radar angle, so agreement with them says nothing about the correction. How they got it is not documented; the dataset's paper (RAMP-CNN, arXiv 2011.08981) says that camera detections and depth estimates were calibrated by hand.

The same paper says that the motion-induced phase should be compensated on the virtual antennas of the second transmitter before the angle FFT. Reading that part of it earlier would have prevented D9.

Decision: the correction belongs in the chain. The reason is the radar's timing and the tuning-day measurement, not a score. The shipped `configs/pipeline.yaml` keeps `tdm_correction: false`, because it is the setting that produced the published results; only its comment changed, so its fingerprint in `reports/final/frozen_settings.txt` no longer matches. Turning it on means choosing the settings again on the tuning days and a full new run.

Two controls were fixed before the test day was read again, and then scored on all days (E18): the correction on or off, and a nearest-neighbour baseline with the tracker's own confirmation and deletion rules. For the test day this is a second scoring.
