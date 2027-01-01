# Experiments

One entry per run that produces a reported number: config, seed, split, data, metrics, and the file in `reports/` that holds the result. Baselines first, then one change at a time. Checks of conventions and data (frame offset, signs, antenna order) are in `DECISIONS.md` D7 to D9.

## E1 (2026-11-17): CA-CFAR detection, baseline

- Config: `configs/pipeline.yaml` (cfar: guard [2, 4], train [6, 8], N = 380, pfa 1e-5, 8 looks, peak grouping), method `ca`. Angle by 8-antenna FFT without TDM correction (D9). Deterministic, no seed.
- Data: development sequences 2019_04_09_pms1000 and 2019_04_30_mlms000 (both tuning days), 1,796 frames, 2,885 labelled pedestrian, cyclist and car boxes.
- Scoring: an object is found if a detection lies within 1.0 m in range and 10 degrees in azimuth (gates set in the config before this run).
- Results (`reports/detection/dev_2seq/summary.csv`, `recall_by_range.csv`): found 99.5 % of moving and 99.4 % of still labelled objects; misses at short range for cyclists (47 of 51 found below 5 m) and at 15 to 20 m for pedestrians (194 of 200); 37.0 points per frame, of which 13.3 moving; 6.21 moving points per frame not near any label; median 27.6 ms per frame for detection and angles (plus 22.9 ms for the FFTs) on the laptop CPU.

## E2 (2026-11-17): OS-CFAR detection

- Same as E1 with method `os` (k = 0.75 N = 285).
- Results: found 100 % of moving and still labelled objects (2,885 of 2,885); 45.7 points per frame, 19.2 moving; 7.78 moving points per frame not near any label; median 204.5 ms per frame for detection and angles.
- Reading: on these two scenes (at most 3 labelled objects per frame) both detectors find nearly everything; OS closes CA's few misses at the cost of 24 % more points and about 7 times the run time. The busier validation-day scenes (up to 12 objects per frame) are needed to see whether masking makes a real difference.

## E3 (2026-11-17): clustering, plain DBSCAN on position (baseline)

- Input: OS-CFAR points (E2), moving points only (|v| >= 0.3 m/s). DBSCAN on (x, y), grid eps 0.5 to 2.0 m, min_samples 1 or 2 (`scripts/run_clustering.py`). Deterministic.
- Data: tuning-day sequences with point clouds so far (2019_04_09_pms1000, 2019_04_30_mlms000): 2,065 moving and 820 still labelled objects.
- Scoring: one-to-one matching of cluster centres to labelled box centres (Hungarian), gate 1 m plus half the box diagonal; recall of moving and still objects, precision (clusters matched to a label), split rate, merge rate.
- Best (eps 0.75 m, min_samples 2; `reports/clustering/dev_2seq/best.csv`): recall of moving objects 0.937, of still objects 0.800 (found through small body motion), precision 0.635, F1 0.757, split rate 0.198, merge rate 0.039, 2.27 clusters per frame, median centre error 0.303 m.

## E4 (2026-11-17): clustering with a speed-aware distance

- Same as E3, with distance sqrt(dx^2 + dy^2 + (w dv)^2), dv circular over the +-8.11 m/s wrap, w from 0.1 to 2.0 m per m/s, eps 0.75 to 2.0 m.
- Best (eps 0.75 m, w 0.1, min_samples 2): recall 0.936, precision 0.631, F1 0.754, split rate 0.210, merge rate 0.038. Larger weights are worse (w 0.5: F1 0.739; `reports/clustering/dev_2seq/grid.csv`).
- Reading: on these two scenes the speed term does not help. Objects are rarely close together (plain merges only 3.9 %), and a walking person's own speed spread (limbs) makes the speed term split people. To be rerun when all twelve tuning-day sequences have point clouds, since busier scenes are where people pass each other.

## E5 to E8 (2026-11-18): tracking on the two development sequences

- Input: clusters from E3's setting (plain DBSCAN, eps 0.75 m, min 2 points) on OS-CFAR points. Sequences 2019_04_09_pms1000 and 2019_04_30_mlms000, 1,796 frames, 2,885 labelled objects (all view). Deterministic.
- Scoring: py-motmetrics; a track matches a labelled object within 1 m plus half the box diagonal; labelled IDs as ground truth (D14). Files: `reports/tracking/<run>/summary.csv`, `speed.csv`, `settings.txt`.

| Run | Tracker | MOTA | IDF1 | ID switches | False tracks | Misses |
| --- | --- | --- | --- | --- | --- | --- |
| E5 (`dev_default`) | nearest neighbour (baseline) | 0.329 | 0.387 | 133 | 1,499 | 295 |
| E5 | Kalman, position only | 0.233 | 0.508 | 29 | 1,963 | 211 |
| E6 (`dev_default`) | Kalman with speed | 0.290 | 0.550 | 20 | 1,796 | 223 |
| E7 (`dev_no_coasting`) | Kalman with speed, report only updated tracks | 0.518 | 0.590 | 51 | 988 | 347 |
| E8 (`dev_no_coasting_confirm_5_of_8`) | E7 + confirm after 5 hits in 8 frames | 0.580 | 0.609 | 27 | 787 | 392 |

- Speed beyond the +-8.11 m/s limit (`speed.csv`, E8): median error 14.65 m/s for the baseline (raw wrapped speed), 1.80 m/s for Kalman on position only, 1.49 m/s for Kalman with speed (43 to 52 matched cases).
- Reading: the Kalman tracker keeps identities far better from the start (switches 133 to 20), but in E5 and E6 its MOTA was below the baseline because of false tracks. A breakdown of E6's 1,739 unmatched tracks (scratch analysis, not a saved result): 40 % were tracks reported while coasting, 42 % far from any label, 15 % near a label (fragments). E7 and E8 address the first two. All of these settings were tuned on two sequences only and are rerun on all twelve tuning-day sequences.

## E9 (2026-11-18): detection on all twelve tuning-day sequences

- Same detectors and gates as E1 and E2; all 12 tuning-day sequences, 10,774 frames, 16,895 labelled pedestrian, cyclist and car boxes (9,113 moving, 7,782 still). Files: `reports/detection/tuning_12seq/`.
- CA-CFAR: found 98.2 % of moving and 97.6 % of still objects; 33.0 points per frame; 5.84 moving points per frame not near a label; 26.6 ms per frame.
- OS-CFAR: found 99.3 % of moving and 98.5 % of still objects; 41.6 points per frame; 7.06 unexplained moving points; 193.6 ms per frame.
- The clearest difference: cyclists at 10 to 15 m, found 85.5 % of the time by CA and 94.9 % by OS (999 labelled), read at the time as the masking case OS is meant for (`reports/figures/detection_recall_vs_range.png`). E19 shows that it is not.

## E10 (2026-11-18): clustering grid on all twelve tuning-day sequences

- Same grid as E3 and E4 (`reports/clustering/tuning_12seq/grid.csv`, `best.csv`).
- Plain DBSCAN, min 2 points: eps 0.75 m F1 0.757 (splits 13.9 %, merges 0.8 %); eps 1.0 m F1 0.768 (8.1 %, 1.2 %); eps 1.5 m F1 0.773 (1.9 %, 2.3 %); eps 2.0 m F1 0.762.
- Best speed-aware: eps 1.5 m, w 0.25, F1 0.775, a tie with plain.

## E11 (2026-11-18): tracking on all twelve tuning-day sequences

- Tracker settings of E8 (D15); clustering eps 0.75, 1.0 and 1.5 m (`reports/tracking/tuning_12seq/`, `tuning_12seq_eps1.0/`, `tuning_12seq_eps1.5/`).

| Clustering eps | Tracker | MOTA | IDF1 | ID switches | False tracks | Misses |
| --- | --- | --- | --- | --- | --- | --- |
| 0.75 m | nearest neighbour (baseline) | 0.279 | 0.335 | 488 | 7,129 | 4,555 |
| 0.75 m | Kalman, position only | 0.480 | 0.537 | 263 | 3,551 | 4,964 |
| 0.75 m | Kalman with speed | 0.497 | 0.539 | 215 | 3,342 | 4,931 |
| 1.0 m | nearest neighbour (baseline) | 0.311 | 0.361 | 407 | 6,655 | 4,571 |
| 1.0 m | Kalman, position only | 0.497 | 0.564 | 222 | 3,290 | 4,983 |
| 1.0 m | Kalman with speed | 0.512 | 0.570 | 163 | 3,092 | 4,985 |
| 1.5 m | Kalman with speed | 0.509 | 0.557 | 173 | 2,909 | 5,206 |

- Moving objects only (still objects ignored): Kalman with speed at eps 1.0 m reaches MOTA 0.546 and IDF1 0.614 (142 switches).
- Speed beyond the +-8.11 m/s limit (eps 0.75 m run, `speed.csv`): median error 5.44 m/s for the baseline's raw speed, 2.28 m/s for Kalman on position only, 1.80 m/s for Kalman with speed (195 to 222 matched cases).
- Most misses are standing people: only moving points are clustered, so a person standing still is found only through small body motion.

## E12 and E13 (2026-11-18): classifying tracks as pedestrian, cyclist or car

- Data: tracks from the E11 pipeline (eps 1.0 m), rebuilt with each track's beamformed micro-Doppler profile (`scripts/build_track_dataset.py`, data/cache/tracks_*.npz). Windows of 30 frames (1 s), stride 10 frames, labelled when at least 60 % of the window's frames match one labelled class. Training: tuning days (745 pedestrian, 267 cyclist, 69 car windows from 20, 10 and 17 tracks). Scoring: validation day (213, 142, 40 windows from 10, 15, 6 tracks). Two tuning sequences (2019_04_09_cms1000, 2019_04_09_css1000) give no tracks: their only labelled object is a car that is never seen moving. Seed 0. Files: `reports/classification/tune_vs_validate/`.
- E12, random forest on 11 window features (400 trees, balanced class weights): macro-F1 0.637 per window and 0.559 per track (30 tracks); recall per window: pedestrian 0.887, cyclist 0.303, car 0.625. Most important features: mean and largest cluster extent, mean ground speed, mean radial speed. Main error: 10 of 15 validation cyclists called pedestrians.
- E13, CNN on the micro-Doppler patch (30 x 255, 3 conv layers, class-weighted, speed axis mirrored at random, 30 epochs): macro-F1 0.497 per window and 0.449 per track; it calls most windows cyclists (cyclist recall 1.0, car 0.1). Training loss fell to 0.18: it overfits.
- Reading: with 47 training tracks, and overlapping windows that are close copies of each other, the CNN learns the training scenes rather than the classes; the random forest on physical features generalises better. The patches are scaled to each frame's own peak, so a weak object's noise floor looks as strong as a signal, which ties the patch texture to range rather than class (`reports/figures/micro_doppler_signatures.png`). Candidate fixes, to test one at a time: scaling patches to the noise floor instead of the peak, and early stopping on held-out tuning sequences instead of a fixed number of epochs.

## E14 (2026-11-18): CNN with patches scaled to the noise floor

- Same as E13, one change: each frame's profile is taken in dB above its own median (the noise floor), clipped to 0 to 40 dB, instead of relative to its own peak (`scripts/train_classifier.py --patch-scale noise`; `reports/classification/tune_vs_validate_noise_scaled/`).
- Result on the validation day: macro-F1 0.415 per window (E13: 0.497) and 0.329 per track (E13: 0.449); it now calls almost everything a pedestrian (pedestrian recall 0.995, cyclist 0.0, car 0.375). Training loss fell further, to 0.100.
- Reading: the scaling is not the main problem; the CNN fits the 47 training tracks and swings to whichever class the validation scenes happen to resemble. E15 keeps E13's peak scaling and limits training instead.

## E15 (2026-11-18): CNN with early stopping on a held-out tuning day

- Same as E13 (peak scaling), one change: the number of epochs is chosen without the validation day, by training on one tuning day and measuring the loss on the other, both ways round, and taking the epoch with the lowest mean held-out loss; the CNN is then retrained on both tuning days for that many epochs (`--early-stopping`; `reports/classification/tune_vs_validate_peak_early_stop/`, incl. `inner_validation.csv`).
- The held-out loss was lowest after 1 epoch: training on 2019-04-30 and checking on 2019-04-09 the loss fell (1.11 at epoch 5, 0.33 at epoch 30), but training on 2019-04-09 (almost only pedestrians) and checking on 2019-04-30 (the cyclists and cars) it rose from the start (3.52 at epoch 5, 6.10 at epoch 30).
- Result: a CNN trained for 1 epoch calls everything a cyclist: macro-F1 0.176 per window, 0.222 per track.
- Reading: the two tuning days hold very different class mixes, so neither can stand in for unseen data while the other trains. With 47 training tracks the micro-Doppler CNN cannot be trained reliably here (E13 to E15); the random forest (E12) stays the classifier.

## E16 (2026-11-18): full rehearsal on the validation day

- Frozen pipeline (OS-CFAR, DBSCAN eps 1.0 m, Kalman tracker with speed, random forest trained on the tuning days) on the 5 validation-day sequences; files `reports/detection/validation_day/`, `reports/tracking/validation_day/` and `validation_day_d19/`, `reports/classification/validation_rehearsal/`, `reports/final/validation_day_summary.csv` and `validation_day_d19_summary.csv`.
- Detection recall, moving objects: OS 0.989 [0.976, 0.998], CA 0.963 [0.922, 0.987] (95 % intervals over sequences).
- Tracking (with D19): Kalman with speed MOTA 0.168 [-0.013, 0.322], IDF1 0.279 [0.142, 0.395] on all objects; nearest neighbour 0.015 [-0.422, 0.236] and 0.232 [0.122, 0.329]. On moving objects only: IDF1 0.394 [0.313, 0.478] against 0.279 [0.200, 0.376].
- Classification per track: random forest macro-F1 0.559 [0.322, 0.734]; speed-only tree 0.324 [0.144, 0.512].
- Reading: the validation day is much harder for tracking than the tuning days (MOTA 0.168 against 0.512). Two sequences (2019_05_09_bm1s007, cm1s003) are full of labelled cars that never move, which a moving-objects tracker does not follow by design (recall 0.16 and 0.05 there on all objects); labels skip many frames inside tracks on this day (1,002 and 1,511 missing frames in bm1s007 and mlms003), so tracked objects in those frames count as false; and false tracks are high in 2019_05_09_pcms002 (1,280 on moving objects). The Kalman tracker still beats the baseline on every view.

## E17 (2026-11-18): the test day, scored once with the frozen settings

- Settings frozen beforehand (`reports/final/frozen_settings.txt`; all 25 fingerprints checked unchanged just before the run). Test day 2019-05-29, 5 sequences, downloaded for this run (3.05 GB, every file CRC-checked). Classifier retrained on the tuning and validation days (958 pedestrian, 409 cyclist, 109 car windows from 30, 25 and 23 tracks). Files: `reports/detection/test_day/`, `reports/tracking/test_day/`, `reports/classification/test_day_final/`, `reports/final/test_day_summary.csv`, figure `reports/figures/results_test_day.png`.

| Stage (95 % interval) | Baseline | Method used |
| --- | --- | --- |
| Moving objects detected | CA-CFAR 0.878 [0.481, 0.981] | OS-CFAR 0.889 [0.481, 0.994] |
| Tracking MOTA, all labelled objects | nearest neighbour 0.048 [-2.557, 0.674] | Kalman with speed 0.263 [-1.739, 0.736] |
| Tracking IDF1, all labelled objects | 0.325 [0.105, 0.436] | 0.480 [0.178, 0.610] |
| Class per track, macro-F1 (18 tracks) | speed only 0.749 [0.448, 0.938] | random forest 0.821 [0.511, 1.000] |

- Class recall per track (random forest): pedestrian 3 of 3, cyclist 9 of 11, car 3 of 4.
- The wide intervals come from one sequence, 2019_05_29_pcms005: its two labelled objects (a car and a cyclist) sit at 73 to 86 degrees azimuth, almost beside the radar, while the radar's moving returns there are around -25 degrees (taken here for unlabelled objects; E19 shows that they are the labelled ones and that the labelled direction is wrong). Detection recall there is 2 of 226 moving objects and tracking MOTA -3.42.
- Post-hoc analysis, not the headline (`reports/final/test_day_without_2019_05_29_pcms005_summary.csv`): without that sequence, OS-CFAR finds 0.977 [0.940, 1.000] of moving objects, and the Kalman tracker with speed reaches MOTA 0.592 [0.140, 0.810] and IDF1 0.570 [0.483, 0.633] against 0.473 [-0.393, 0.750] and 0.397 [0.293, 0.452] for nearest neighbour. Classification is unchanged (that sequence gives no labelled tracks).
- Speed beyond the wrap: the test day has no genuinely fast labelled objects. The 45 matches labelled faster than 8.11 m/s are label jumps (for example a pedestrian labelled at -34.9 to +32.4 m/s and cyclists at -15.9 to +11.1 m/s, tracked at about 1 m/s), so the median error of 14.9 m/s there measures the labels, not the tracker. The evidence for speed unwrapping is the tuning days (E11) and the synthetic test.

## E18 (2027-01-01): two controls for the tracking result

- Why: the baseline of E5 to E17 links each cluster to the previous frame only, so a single missed frame gives a new ID and nothing is confirmed, while the Kalman tracker does both. And the published angles lack the TX2 correction (D22).
- What: `scripts/score_controls.py`, same points, clusters, tracker settings and scoring as E11, E16 and E17, all labelled objects. Added: a nearest-neighbour tracker with the Kalman tracker's own confirmation (5 hits in 8 frames) and deletion (8 missed frames), and every tracker with the TX2 correction on (the correction alone, without the wrap test that `tdm_correction: true` also turns on). Fixed before the run; nothing was tuned. The test day had been scored once before.
- IDF1 (`reports/tracking/controls/summary.csv`):

| Days | Angles | Linked frame to frame | Same, managed | Kalman, position only | Kalman with speed |
| --- | --- | --- | --- | --- | --- |
| Tuning | published | 0.361 | 0.551 | 0.564 | 0.570 |
| Tuning | corrected | 0.343 | 0.535 | 0.542 | 0.542 |
| Validation | published | 0.232 | 0.284 | 0.278 | 0.279 |
| Validation | corrected | 0.233 | 0.291 | 0.277 | 0.288 |
| Test | published | 0.325 | 0.475 | 0.488 | 0.480 |
| Test | corrected | 0.369 | 0.493 | 0.514 | 0.468 |

- Kalman with speed minus frame-to-frame linking, test day: +0.156 (+0.073 to +0.191) published, +0.099 (+0.041 to +0.117) corrected, better in 4 of 5 and 4 of 5 recordings (`paired_idf1.csv`; 95 % intervals over recordings).
- Kalman with speed minus the managed baseline: tuning +0.019 (-0.020 to +0.047), validation -0.005 (-0.019 to +0.008), test +0.005 (-0.021 to +0.025) (published angles). No gain is shown. The managed baseline also switches identities less often: 28 against 85 on the test day, 105 against 134 on the validation day, 121 against 163 on the tuning days.
- Kalman with speed minus position only, test day: -0.008 (-0.031 to +0.038) published, -0.046 (-0.067 to -0.001) corrected. Radial speed in the filter did not improve identities; with the correction it made them worse. Cause open, to be studied on the tuning days.
- Reading: the published gain in IDF1 is real against frame-to-frame linking and holds with either angle setting, but it comes from track management.

## E19 (2027-01-01): how much do the labels and the scoring rules decide?

- What: `scripts/check_scoring.py` on the cached points of all recordings; nothing tuned (`reports/checks/scoring_*.csv`).
- 2019_05_29_pcms005: for 92.5 % of its 226 moving labelled positions a moving point has the labelled distance (1 m) and speed (1 m/s), against 1.0 % when the labels are moved by 300 to 500 frames. The points lie at -44 to -2 degrees, the labels at 76 to 86. The camera shows the objects in front. The labelled direction is wrong, and the radar sees what is labelled.
- Chance level of the detection rule: with points from 5 or 10 s earlier or later in the same recording, 0.452 of the moving objects of the test day still count as found with OS-CFAR and 0.384 with CA-CFAR. With a moving point required, recall is 0.874 for OS and 0.844 for CA on the test day, 0.969 and 0.945 on the tuning days, 0.932 and 0.859 on the validation day: OS-CFAR leads on every day.
- Cyclists at 10 to 15 m, tuning days: OS-CFAR finds 94 labelled positions that CA-CFAR misses. In 84 of them every OS point in the gate stands still, and in 85 CA-CFAR has a moving point within 2 m and 15 degrees. The gap in E9 is made by the gate, not by masking.
- Labelled speeds beyond the limit: on the tuning days 154 of 247 have a radar point at the matching wrapped speed, on the test day 13 of 70. The other labelled speeds are mostly jumps in the labels, so medians over all of them say little about the tracker.
- Label IDs: 48 on the test day, with at most three objects labelled at the same time.
- The 18 test-day tracks behind the class scores follow 14 label IDs: 3 pedestrians, 9 cyclists and 2 cars.
- Own speed on all 22 recordings (`scripts/check_egomotion.py`, before only the tuning days): median at most 0.02 m/s and 95th percentile at most 0.141 m/s in every recording, so all are parked. In some single frames the fit follows a large passing vehicle instead of the still world and gives up to about 9 m/s (`reports/figures/ego_speed.png`), so one frame alone must not be trusted.
