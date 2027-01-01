# Research log

Only sources that were actually opened are listed. Each entry says what was read and what it was used for. "Not stated" means the page does not say it. Pages that failed to load are listed too, so nobody counts them as checked.

## 2026-11-16: choosing the dataset

### Chosen: raw ADC recordings from a TI AWR1843 board (University of Washington)

- **GitHub repository and README:** https://github.com/Xiangyu-Gao/Raw_ADC_radar_dataset_for_automotive_object_detection
  - Recorded with a "TI AWR 1843 board", 2 transmit and 4 receive antennas, time-division multiplexing, forming a "1D-MIMO virtual array with 8 elements".
  - Raw ADC data in .mat format, 4 dimensions: samples (128), chirps (255), receivers (4), transmitters (2).
  - About 19,800 frames with synchronised camera images (1440 x 1080 jpg) and labels; recorded "on the campus, road, and parking lot during the daytime"; each run has objects moving or standing for about 30 seconds.
  - Label row per object: `[uid, class, px, py, wid, len]`; uid is "the unique tracking id of objects in this sequence"; px in [-20 m, 20 m], py in [1 m, 24 m]. Label map: person 0, car 2, motorbike 3, bus 5, truck 7, cyclist 80.
  - Code licence: "This tool is released under MIT license" (LICENSE file: MIT, copyright 2022 Xiangyu Gao). No data licence stated in the README.
  - `docs/` holds three figures only; no sequence list in the repository.
  - A Google Drive link for `Automotive.zip` (README update of May 2025 says the link was fixed).
- **config.py in the same repository:** start frequency 77.0 GHz, bandwidth 0.67 GHz, chirp duration 60 us, slope 21 MHz/us, 128 ADC samples, sample rate 4000 ksps, 255 loops, frame period 33.33 ms (30 frames per second).
- **IEEE DataPort record:** https://ieee-dataport.org/documents/raw-adc-data-77ghz-mmwave-radar-automotive-object-detection
  - Licence: "Creative Commons Attribution" (link to CC BY 4.0).
  - File `Automotive.zip`, "Size: 14.71 GB"; download needs an IEEE DataPort subscription.
  - Citation: Gao, Luo, Xing, Roy, Liu, "Raw ADC Data of 77GHz MMWave radar for Automotive Object Detection", IEEE Dataport, 2022, doi 10.21227/xm40-jx59.
- **RAMP-CNN paper:** https://arxiv.org/html/2011.08981 (cross-checked on ar5iv). X. Gao et al., "RAMP-CNN: A Novel Neural Network for Enhanced Automotive Radar Object Recognition", IEEE Sensors Journal 21(4), 2021, pp. 5119-5132.
  - Data from "two TI AWR1843 EVM radars", 2 TX and 4 RX, 255 chirps per frame, 30 frames per second, 670 MHz swept bandwidth, 120 us per chirp loop, 128 samples; expected range resolution 0.23 m, velocity resolution 0.065 m/s, angle resolution about 15 degrees.
  - Platform: a vehicle-mounted platform that is driven, plus a curbside set-up and a parking-lot scenario.
  - Labels: camera based (Mask R-CNN detection and an unsupervised depth estimate), then "manually calibrated".
  - The paper's own data (UWCR, about 92,000 labelled frames, 3 classes) is larger than the public release, and the paper does not say how it relates to it. Its train/test split method is not stated.
  - Use: prior work. This project does not compare its numbers directly with the paper's, because the data and split differ.
- **Google Drive page for `Automotive.zip`:** https://drive.google.com/file/d/1OfqXXgoFg6xRYZkRqPJye4cQ29Fomh3l/view (file name only; the page shows no size).
- **Archive file list, read without downloading the data:** the zip's central directory was read over HTTP range requests (5 requests) from the Google Drive download address. Result: 15,798,165,115 bytes (this is 14.71 GiB, matching the DataPort size), 59,351 entries, 26,126,607,111 bytes unpacked, 22 sequence folders recorded on 2019-04-09 (6), 2019-04-30 (6), 2019-05-09 (5) and 2019-05-29 (5), each with `images_0`, `radar_raw_frame` and `text_labels` subfolders. File counts: 19,754 radar frames, 19,722 label files, 19,786 images. Per-sequence sizes are in `DATA_CARD.md`. No sign-in was needed and the server honours range requests, so single sequences can be downloaded on their own.

### Considered and not chosen

- **CARRADA:** https://arthurouaknine.github.io/codeanddata/carrada, https://github.com/valeoai/carrada_dataset, https://arxiv.org/html/2005.01456v6
  - 77 GHz, "2 Tx and 4 Rx producing a total of 8 virtual antennas"; 4 GHz sweep, 64 chirps, 256 samples; 0.20 m range resolution, 50 m maximum range, 0.42 m/s velocity resolution.
  - Released: range-Doppler (256 x 64) and range-angle (256 x 256) maps and RAD tensors; raw ADC samples not stated.
  - Sparse points, boxes and masks for pedestrian, car and cyclist; "Each instance has an identification number"; 30 sequences, 12,666 frames (21.1 min); one or two objects per scene on a test track; labels made semi-automatically from the camera.
  - Data licence CC BY-NC-SA 4.0; code GPL-3.0. `Carrada.tar.gz` 23 GB (about 90 GB unpacked); `Carrada_RAD.tar.gz` 176 GB.
  - Not chosen: no raw samples, non-commercial, large.
- **RADDet:** https://github.com/ZhangAoCanada/RADDet, https://arxiv.org/abs/2105.00363, https://arxiv.org/html/2105.00363v1
  - TI AWR1843-BOOST; README: "The `ADC` folder contains raw radar ADC data"; paper: raw ADC shape (256, 8, 64); RAD tensors (256, 256, 64); 10,158 frames; classes person, bicycle, car, motorcycle, bus, truck; track IDs not stated.
  - Data licence in README: CC BY 4.0. Google Drive account closed (links unavailable); ADC data on BaiduPan.
  - Not chosen: the Google Drive links are gone and the raw data is only on BaiduPan; no track IDs.
- **RADIal:** https://github.com/valeoai/RADIal, https://arxiv.org/abs/2112.10646, https://arxiv.org/html/2112.10646v3
  - 12 TX x 16 RX, 192 virtual antennas; raw ADC released; 91 sequences, about 2 hours, 25,000 synchronised frames, 8,252 labelled; vehicles only (9,550 boxes); no track ID field; licence not stated.
  - Not chosen: vehicles only, no licence stated, not a single-chip sensor.
- **ColoRadar:** https://arpg.colorado.edu/coloradar/ (the older address https://arpg.github.io/coloradar/ returned 404)
  - TI AWR1843BOOST with DCA1000 "for raw data capture" plus a TI MMWCAS-RF-EVM cascade; Ouster OS1 lidar; Microstrain IMU; 52 sequences, more than 145 minutes; Apache 2.0; per-sequence zips on SharePoint, sizes not stated; evaluation section "To be included".
  - Not chosen: no object labels. Possible later use for ego-motion.
- **RaDICaL:** https://publish.illinois.edu/radicaldata/ returned HTTP 410 and https://databank.illinois.edu/datasets/IDB-3289560 returned HTTP 403. Nothing verified.
- **RadarScenes:** https://radar-scenes.com/ and https://radar-scenes.com/dataset/about (the download page returned 404)
  - Four radar sensors, point clouds with "point-wise class labels as well as track-ids", over 4 hours, more than 7,500 unique objects, Ulm 2016 to 2018; CC BY-NC-SA 4.0; hosted on Zenodo (record 4559821, not opened).
  - Not chosen: point clouds only, so no signal processing; non-commercial.
- **CRUW:** https://www.cruwdataset.org/, /introduction, /download
  - "Radar (x2): TI AWR1843 + DCA1000"; radar labels are object classes and centres; academic or non-profit non-commercial research only; download page covers the ROD2021 subset only.
  - Not chosen: published data level is RF images, not raw samples; non-commercial.
- **View-of-Delft:** https://intelligent-vehicles.org/datasets/view-of-delft/, https://github.com/tudelft-iv/view-of-delft-dataset, its `docs/SENSORS_AND_DATA.md` and the research-use licence page
  - ZF FRGen21 3+1D radar point clouds (x, y, z, RCS, radial speed, compensated radial speed, time); 3D boxes for 13 classes with track IDs; 8,600+ frames; access by request for "Master- and PhD-students, and staff of academic and non-profit research institutions".
  - Not chosen: point clouds only, and an undergraduate is likely not eligible.

## 2026-11-16: tools

- **MATLAB Online free tier:** https://www.mathworks.com/products/matlab-online/matlab-online-versions.html, https://www.mathworks.com/products/matlab-online.html, https://www.mathworks.com/products/matlab-online/limitations.html
  - Free tier: MATLAB, Simulink and nine toolboxes (Control System, Curve Fitting, Deep Learning, Image Processing, Optimization, Signal Processing, Statistics and Machine Learning, Symbolic Math, Text Analytics); 20 hours per calendar month; 15 minutes continuous compute; 15 minutes idle timeout; 5 GB MATLAB Drive (licensed: 90 min, 60 min, 20 GB).
  - Use: the frame cross-check (`matlab/crosscheck_frame.m`) only needs base MATLAB FFTs and fits these limits.
- **MATLAB DCA1000 offline example:** https://www.mathworks.com/help/radar/ug/getting-started-recording-offline-processing-dca1000evm-example.html. Records raw ADC with a DCA1000 and reads it back with `dca1000FileReader` (since R2024b); needs Radar Toolbox's TI support package. Not needed here because the frames are already .mat files.
- **Sensor Fusion and Tracking Toolbox:** https://www.mathworks.com/help/fusion/multi-object-trackers.html, https://www.mathworks.com/help/fusion/visualization-and-analytics.html. Trackers `trackerGNN`, `trackerJPDA`, `trackerTOMHT`, `trackerPHD`, `trackerGridRFS`; metrics `trackCLEARMetrics` (since R2023a), `trackOSPAMetric`, `trackGOSPAMetric`. Licensed only; used for an optional comparison.
- **dbscan in MATLAB:** https://www.mathworks.com/help/stats/dbscan.html. Statistics and Machine Learning Toolbox, introduced in R2019a.
- **Rerun:** https://github.com/rerun-io/rerun, https://rerun.io/docs. Licence Apache-2.0 and MIT; `pip install rerun-sdk`; logs images, point clouds and time series on a timeline; recordings saved as `.rrd` and replayed in the viewer. Use: replay viewer and hero animation.
- **Stone Soup:** https://github.com/dstl/Stone-Soup. MIT; "a framework for the development and testing of tracking and state estimation algorithms" from the UK Defence Science and Technology Laboratory. Use: independent check of my tracker. Its component list (filters, data association, metrics) was not read yet: check in its documentation before relying on it.
- **py-motmetrics:** https://github.com/cheind/py-motmetrics. MIT; MOTA, MOTP, IDF1, precision, recall, track quality counts, and HOTA-related metrics. Use: tracking scores.
- **OpenRadar:** https://github.com/PreSenseRadar/OpenRadar. Apache-2.0; "implementation of TI mmwave radar DSP stack". Possible reference for TI data conventions; not a dependency.
- **TI mmWave Sensing Estimator:** https://dev.ti.com/gallery/view/mmwave/mmWaveSensingEstimator/ did not render for an automated reader (the page needs JavaScript). Not verified; to be opened in a normal browser.

## Values computed from the published settings (to check on the data)

Using c = 3e8 m/s, 77 GHz (wavelength 3.89 mm), 0.67 GHz swept bandwidth, 21 MHz/us slope, 4 Msps, 255 loops of 120 us, 8 virtual antennas at half-wavelength spacing:
- range resolution c / 2B = 0.224 m (paper: about 0.23 m)
- maximum range fs c / 2S = 28.6 m if the samples are complex, 14.3 m if real (labels reach 24 m, which points to complex samples)
- maximum unambiguous speed wavelength / 4Tc = +-8.1 m/s; speed resolution wavelength / 2NTc = 0.064 m/s (paper: 0.065 m/s)
- angle resolution about 2 / N radians = 14 degrees at boresight (paper: about 15 degrees)
- active chirp time per frame 255 x 120 us = 30.6 ms of the 33.3 ms frame period

## Candidate research question (no literature check yet)

On real single-chip data with only 8 virtual antennas, how much do tracking with Doppler unwrapping and per-track micro-Doppler features improve pedestrian and cyclist recognition over frame-by-frame detection? This stays a candidate question until a literature search on radar tracking and classification with TI single-chip sensors is logged here.

## To read next

- Stone Soup documentation: Kalman filters, data association (GNN, JPDA), metrics.
- TI application notes on TDM-MIMO and the mmWave SDK processing chain (find on ti.com).
- Recent surveys of radar perception datasets and methods, for the literature check above.

## 2026-11-17: the dataset repository's diagrams

- **File list of the dataset repository** (GitHub API, `git/trees/main`): `README.md`, `config.py`, `LICENSE`, three figures in `docs/`, and editor settings; no processing code.
- **`docs/frame_structure.png`** (opened): each frame is N chirp loops; in each loop TX1 sends a chirp and then TX2; samples are taken along each chirp.
- **`docs/mimo.png`** (opened): TX1 and TX2 are 4d apart, the 4 RX are d apart; the phase sequence is 0, w, 2w, 3w for TX1 and 4w, 5w, 6w, 7w for TX2, which together form one 8-element virtual array.
- Use: confirms the virtual-antenna order used in `mimo.py` and that the hardware takes turns between transmitters. The samples contain the motion phase this implies (`DECISIONS.md` D22; an earlier note here said the opposite). The authors' RAMP-CNN paper (arXiv 2011.08981) compensates it before the angle FFT, following Bechter, Roos and Waldschmidt, "Compensation of motion-induced phase errors in TDM MIMO radars", IEEE Microwave and Wireless Components Letters 27(12), 2017.
