# Data card

Facts below were read on 2026-11-16 from the pages listed in `RESEARCH_LOG.md`, then checked on the data where marked "checked". Downloaded so far (2026-11-16): the label files of all 22 sequences and two full sequences (see `reports/data/downloads.csv`).

## Source

| Item | Value |
| --- | --- |
| Name | Raw ADC Data of 77GHz MMWave radar for Automotive Object Detection |
| Authors | Gao, Luo, Xing, Roy, Liu (University of Washington); full first names to copy from the DataPort citation at download time |
| Publisher, year | IEEE DataPort, 2022 |
| DOI | 10.21227/xm40-jx59 |
| Tools repository | https://github.com/Xiangyu-Gao/Raw_ADC_radar_dataset_for_automotive_object_detection (MIT) |
| Version used | `Automotive.zip`, 15,798,165,115 bytes, 59,351 entries, from the Google Drive link in the repository README (file id `1OfqXXgoFg6xRYZkRqPJye4cQ29Fomh3l`). The same file on IEEE DataPort is listed as 14.71 GB (= 14.71 GiB, so the sizes match). Only selected entries are downloaded; each file is checked against the zip's CRC-32 and its SHA-256 is listed in `data/raw/<sequence>/manifest_*.csv`. |
| Data licence | Creative Commons Attribution 4.0 (CC BY 4.0), as shown on the IEEE DataPort record. The GitHub README states no data licence. Attribution: cite the dataset and the RAMP-CNN paper. |
| Access | Google Drive: no sign-in needed, range requests work (single sequences can be pulled). IEEE DataPort: needs a subscription. |

Citations requested by the authors:
- Gao, Luo, Xing, Roy, Liu, "Raw ADC Data of 77GHz MMWave radar for Automotive Object Detection", IEEE Dataport, 2022, doi 10.21227/xm40-jx59.
- X. Gao et al., "RAMP-CNN: A Novel Neural Network for Enhanced Automotive Radar Object Recognition", IEEE Sensors Journal, vol. 21, no. 4, pp. 5119-5132, 2021, doi 10.1109/JSEN.2020.3036047.

## Sensor

| Item | Value | Source |
| --- | --- | --- |
| Radar | TI AWR1843 board | README, paper |
| Antennas | 2 transmit, 4 receive, time-division MIMO, 8-element virtual array | README, paper |
| Start frequency | 77.0 GHz | config.py |
| Swept bandwidth | 0.67 GHz | config.py, paper |
| Chirp | 60 us per transmitter, slope 21 MHz/us, 128 samples at 4 Msps | config.py |
| Chirp loops per frame | 255 (each loop: TX1 then TX2, 120 us) | config.py, paper |
| Frame rate | 30 frames per second (33.33 ms) | config.py, paper |
| Camera | 1440 x 1080 jpg, synchronised | README |
| Capture board | not stated | |
| Antenna order and timing | dataset diagrams: TX1 then TX2 in each chirp loop; virtual antennas 0 to 3 from TX1, 4 to 7 from TX2, half-wavelength spacing. Checked: this order and positive angle = positive x fit the labels best (median angle error 1.08 degrees on 2,065 moving objects) | `docs/frame_structure.png`, `docs/mimo.png` in the dataset repository; `reports/checks/angle_summary.csv` |
| TX2 motion phase | measured: present in the samples (slope 1.01 (0.93 to 1.05) of the phase that motion predicts, tuning days), so moving targets need the textbook TDM correction. Version 1.0.0 said the opposite, because it trusted the labelled azimuth. The authors' RAMP-CNN paper says this phase should be compensated before the angle FFT | `reports/checks/tx_timing.csv`, `DECISIONS.md` D22 |
| Real or complex samples, dtype | checked: complex (I/Q) samples, whole-number ADC counts stored as complex128; largest magnitude 193 and 229 in the two checked sequences | `reports/data/sequence_summary.csv` |
| File format | checked: MAT 5.0 file per frame, one variable `adcData` of shape (128, 255, 4, 2) | `reports/data/sequence_summary.csv` |

Computed limits (formulas in `LEARNING.md` section 1, code in `radar_config.py`): range resolution 0.223 m (sampled bandwidth 672 MHz), maximum range 28.6 m (the samples are complex, so the 14.3 m real-sampling case does not apply), unambiguous speed +-8.1 m/s, speed resolution 0.064 m/s, angle resolution about 14 degrees at boresight.

## Content

- Raw ADC per frame: one .mat file per frame in `radar_raw_frame/`, array of 128 samples x 255 chirps x 4 receivers x 2 transmitters (README order).
- Frame numbering (checked on two sequences): radar files `000002.mat` to `000899.mat` (898 frames, no gaps); camera images `0000000000.jpg` onwards (898 and 900 images); label files from `0000000003.csv`. Whether the same number means the same instant is not stated by the authors. Checked on moving objects of both development sequences: radar frame k matches label frame k (cars: median range error 0.323 m at offset 0 against 0.632 m at -3; `DECISIONS.md` D7 and D8), uncertain by about one frame.
- Labels per frame: CSV in `text_labels/`, one row per object: `uid, class, px, py, wid, len`. uid is the tracking ID within a sequence; px (lateral, -20 to 20 m) and py (forward, 1 to 24 m) are the box centre in metres; wid and len are the box size in metres. Class codes: person 0, car 2, motorbike 3, bus 5, truck 7, cyclist 80.
- Checked on all 19,722 label files (`scripts/check_labels.py`, results in `reports/data/label_counts_by_sequence.csv`, `label_counts_by_day.csv`, `label_checks.csv`): no header row; some files write integers as "12.00"; empty files mean no labelled object; label files start at frame 3 in 20 sequences and at frame 0 in two; box sizes are fixed per class (pedestrian 0.7 x 0.7 m, cyclist 0.6 x 1.7 m, car 1.8 x 4.5 m, motorbike 0.8 x 2 m, truck 2.6 x 15 m, width and length sometimes swapped).
- Label issues found (handling decided before any tracking score, see `DECISIONS.md` D5): an undocumented class code 1 (box size of a cyclist) in two 2019-05-09 sequences; IDs that change class within a sequence (two sequences); IDs that appear twice in one frame (six sequences); three sequences that are mostly empty (2019_04_30_cm1s000, 2019_05_29_cm1s014, 2019_05_29_pcms005).

Labelled tracks per day (an ID counted once per sequence, IDs that change class left out):

| Day | Sequences | Pedestrian | Cyclist | Car | Other |
| --- | --- | --- | --- | --- | --- |
| 2019-04-09 | 6 | 32 | 1 | 2 | 0 |
| 2019-04-30 | 6 | 21 | 18 | 28 | 0 |
| 2019-05-09 | 5 | 50 | 50 | 94 | class code 1 only |
| 2019-05-29 | 5 | 14 | 26 | 8 | 3 motorbike, 4 truck |
- How labels were made (paper): camera-based detection (Mask R-CNN) with an unsupervised depth estimate, then manual calibration. They are reference positions with their own error, not survey-grade ground truth.
- Scenes: campus, road and parking lot, daytime only. Platform: driven vehicle or curbside, per sequence not stated. No ego odometry stated.

### Sequences (from the archive's file list)

| Sequence | Files | Packed MB | Unpacked MB |
| --- | --- | --- | --- |
| 2019_04_09_bms1000 | 2,692 | 621.0 | 1,129.5 |
| 2019_04_09_cms1000 | 2,697 | 678.2 | 1,131.6 |
| 2019_04_09_css1000 | 2,691 | 693.4 | 1,135.1 |
| 2019_04_09_pms1000 | 2,694 | 662.7 | 1,173.1 |
| 2019_04_09_pms2000 | 2,694 | 669.2 | 1,145.4 |
| 2019_04_09_pms3000 | 2,694 | 680.6 | 1,156.2 |
| 2019_04_30_cm1s000 | 2,697 | 762.1 | 1,204.7 |
| 2019_04_30_mlms000 | 2,698 | 814.1 | 1,284.0 |
| 2019_04_30_mlms001 | 2,698 | 807.2 | 1,280.3 |
| 2019_04_30_pbms002 | 2,698 | 671.1 | 1,182.2 |
| 2019_04_30_pbss000 | 2,698 | 688.2 | 1,181.7 |
| 2019_04_30_pcms001 | 2,698 | 819.6 | 1,284.6 |
| 2019_05_09_bm1s007 | 2,698 | 794.8 | 1,224.5 |
| 2019_05_09_cm1s003 | 2,698 | 822.0 | 1,256.3 |
| 2019_05_09_mlms003 | 2,698 | 789.6 | 1,216.3 |
| 2019_05_09_pbms004 | 2,698 | 907.7 | 1,256.8 |
| 2019_05_09_pcms002 | 2,697 | 856.9 | 1,250.5 |
| 2019_05_29_bcms000 | 2,698 | 624.7 | 1,139.0 |
| 2019_05_29_cm1s014 | 2,698 | 607.8 | 1,131.8 |
| 2019_05_29_mlms006 | 2,698 | 590.7 | 1,114.2 |
| 2019_05_29_pbms007 | 2,698 | 631.8 | 1,141.0 |
| 2019_05_29_pcms005 | 2,698 | 589.9 | 1,107.9 |

Files per sequence include the folder entries and the three subfolders (images, radar frames, labels), so a sequence holds about 898 frames (about 30 s at 30 frames per second). Totals: 19,754 radar frames, 19,722 label files, 19,786 images; the mismatch is checked frame by frame in the first data step. The letters in the sequence names are not explained by the authors, so class content per sequence is counted from the labels, not guessed from names.

### Found while scoring

- The labelled azimuth is not an independent angle reference: it leans the same way as the radar angle without the two-transmitter correction, by 0.71 (0.47 to 0.81) degrees per m/s of radial speed on the tuning days and 0.69 (0.53 to 0.92) on the test day (`reports/checks/tx_timing.csv`).
- One road user often has several label IDs: there are 48 IDs on the test day but at most three objects labelled at the same time, and 28 IDs in 2019_05_29_mlms006 alone (`reports/checks/scoring_label_ids.csv`). A tracker that follows a person without a break is then scored as if it had missed the ID changes, which lowers IDF1 for every tracker.

- 2019_05_29_pcms005: the labelled direction is wrong. The labels put a car (a truck in the images) and a cyclist at 73 to 86 degrees azimuth, but the camera shows both in front, and a moving radar point has the labelled distance and speed in 92.5 % of the labelled positions (1.0 % by chance), at azimuths from -44 to -2 degrees (`reports/checks/scoring_label_match.csv`, E19). Version 1.0.0 took these radar points for other, unlabelled objects.
- Labelled positions jump in places, which makes labelled speeds impossible (for example a pedestrian at -34.9 to +32.4 m/s on 2019-05-29); labelled speeds above the radar's limit are therefore not reliable ground truth for speed (E17).
- 2019_05_29_pbms007: the labels hand one cyclist over from ID 1 to ID 7 around frame 333, and frame 335 holds both IDs (about 1 m apart, one box turned 90 degrees) while the camera shows one rider. Scoring counts this as one switch in the ground truth; found while choosing the README picture, which uses frame 357 instead.
- Two tuning sequences (2019_04_09_cms1000, 2019_04_09_css1000) and two validation sequences (2019_05_09_bm1s007, 2019_05_09_cm1s003) are dominated by labelled cars that never move (E12, E16).

## Split (by recording day, fixed before any tuning)

| Use | Days | Sequences |
| --- | --- | --- |
| Tuning and training | 2019-04-09, 2019-04-30 | 12 |
| Validation | 2019-05-09 | 5 |
| Test, used at the end (a second time for the controls of E18) | 2019-05-29 | 5 |

Splitting by day keeps neighbouring frames and whole recordings on one side. It does not guarantee new places or people: a large parking lot that looks the same appears on 2019-04-09, 2019-04-30 and 2019-05-29, and the dataset does not say who was recorded. If the class count step shows a day without one of the three main classes, the split is changed before any result is seen, and the change goes into `DECISIONS.md`.

## Storage plan

- First: two tuning-day sequences (about 1.3 to 1.5 GB packed), downloaded one at a time with size and CRC-32 checks against the archive's directory.
- Later (with approval): all 22 sequences, 15.8 GB packed, 26.1 GB unpacked. Raw data stays in `data/raw/`, which git ignores. Derived point clouds and tracks are small and cached in `data/cache/`.

## Known limits

- Short range and low unambiguous speed (computed above): faster cars wrap around in Doppler.
- About 14 degree angle resolution: nearby objects merge in single frames.
- Camera-derived reference positions; daytime only; one campus area; recorded in 2019.
- Research and education use; any public result says which sequences and split it used.
