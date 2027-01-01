# Learning notes

One section per core part of the project: the maths, the design choice, the alternatives rejected, and three questions with short answers.

## 1. From chirp settings to radar limits

Code: `src/radar_perception/radar_config.py`; tests: `tests/test_radar_config.py`.

**Idea.** An FMCW radar sends chirps whose frequency rises at a constant slope S. The echo from a target at range R comes back 2R/c later, so mixing it with the chirp being sent gives a beat tone at f_b = S * 2R / c. Everything the radar can and cannot see follows from the chirp settings.

**Maths** (settings from the recordings: 77 GHz start, S = 21 MHz/us, N = 128 samples at fs = 4 Msps, 2 transmitters taking turns with 60 us chirps, 255 loops, 2 x 4 antennas):
- sampled bandwidth B = S * N / fs = 672 MHz; range resolution c / 2B = 0.223 m
- highest beat tone fs with complex samples (fs / 2 if real), so maximum range R_max = fs * c / 2S = 28.6 m (14.3 m if real)
- the same transmitter fires every Tc = 2 x 60 us = 120 us; a target moving at v changes the echo phase by 4 pi v Tc / lambda per loop; this step must stay within +-pi, so v_max = lambda / 4Tc = 8.1 m/s; speed resolution lambda / (2 * 255 * Tc) = 0.064 m/s
- 2 x 4 antennas act as 8 virtual antennas at half-wavelength spacing; angle resolution about 2 / 8 rad = 14.3 degrees at boresight
- the wavelength is taken at the 77 GHz start frequency; at the centre of the sampled sweep the speed limit is about 0.4 % lower (8.08 m/s)
- one frame of chirps lasts 255 x 120 us = 30.6 ms inside the 33.3 ms frame period

**Design choice.** The limits are computed from the YAML settings, not typed in, and tested against hand calculations and the values quoted in the dataset paper (0.23 m, 0.065 m/s, about 15 degrees). If a setting turns out wrong on the data (for example real instead of complex samples), one line changes and every limit follows.

**Alternatives rejected.**
- Using the configured 0.67 GHz instead of the sampled 672 MHz: the numbers barely differ here, but only the bandwidth swept while sampling sets resolution.
- Using the 60 us chirp time for the speed limit: wrong with two transmitters taking turns, it would double v_max to 16.2 m/s.

**Questions and short answers.**
1. *Why does time-division MIMO halve the maximum unambiguous speed?* Each transmitter only fires every second chirp, so the phase of a target is sampled every 120 us instead of 60 us; the phase-step limit of +-pi then allows half the speed.
2. *Which bandwidth sets range resolution?* The bandwidth swept while the ADC is sampling, S * N / fs, here 672 MHz, giving c / 2B = 0.223 m.
3. *Why does complex (I/Q) sampling double the maximum range?* With I and Q, positive and negative beat frequencies can be told apart, so the full band up to fs is usable instead of fs / 2, and R_max = fs * c / 2S.

## 2. Range and Doppler processing of one frame

Code: `src/radar_perception/cube.py`; synthetic frames: `src/radar_perception/simulate.py`; tests: `tests/test_cube.py`; checks on real data: `scripts/check_sync.py`, `scripts/plot_frame_chain.py`.

**Idea.** A frame is a block adc[sample, loop, rx, tx]. Within one chirp, each target is a tone whose frequency is proportional to its range, so an FFT along the 128 samples gives a range profile. From one chirp loop to the next, a moving target's phase turns by a fixed step proportional to its speed, so a second FFT along the 255 loops gives a speed spectrum in every range bin. Power summed over the 8 antenna channels gives the range-Doppler map.

**Maths.**
- Range bin k sits at beat frequency k fs / N_fft, so at range k fs c / (2 S N_fft); with 128 bins over 28.55 m that is one bin per 0.223 m.
- Doppler bin m (after moving zero speed to the centre) sits at f_D = m / (N_loops Tc), so at speed f_D lambda / 2. With 255 bins this is 0.0636 m/s per bin, from -8.1 to +8.1 m/s.
- A Hann window on both axes lowers sidelobes from -13 dB (no window) to about -31 dB, at the cost of a main lobe about twice as wide (null to null). That matters for a weak target a few metres from a strong one, such as a cyclist next to a close pedestrian.
- Subtracting each chirp's mean removes the DC offset of the ADC before the range FFT. Subtracting the mean over loops in each range bin removes everything that does not move (zero-Doppler), which is how the "moving only" profile and the range-time maps are made.

**Checked on real data, not assumed.**
- Direction of the range axis: with the normal bin order the strongest moving return sits 0.21 m (median) from the labelled pedestrian; with mirrored bins it is 13.4 m off. So no flip is needed.
- Speed sign: the radar speed of the strongest moving return correlates with the labelled range rate at +0.73 (706 frames, signs agree in 80 %), so positive speed means moving away.
- Frame alignment: on the single pedestrian the smallest error was at offset -3, but the minimum was shallow (0.211 m at -3, 0.216 m at 0), because a walking person moves only about 4 cm per frame. Cars, which move about 20 cm per frame, then gave a sharp minimum at offset 0 (0.323 m, against 0.632 m at -3), so the offset is 0 (`DECISIONS.md` D8). Lesson: check alignment with the fastest objects available.

**Design choice.** Sign conventions and the frame offset live in `configs/pipeline.yaml`, set from these checks, and the simulator writes frames in the textbook convention so tests can also check the mirrored case (conjugated samples flip both range and speed).

**Alternatives rejected.**
- No window: simpler, but a strong car's sidelobes would bury a pedestrian 2 to 3 m away.
- Zero padding the Doppler FFT to 256: harmless, but with 255 loops a 255-point FFT keeps exactly one bin per resolution cell and a symmetric speed axis.
- Taking the speed sign from a textbook: TI devices and capture tools differ in how they mix and store I and Q, so the sign was measured instead.

**Questions and short answers.**
1. *Why window before the FFT, and what does it cost?* A window tapers the ends of the record so the spectrum leaks less: Hann sidelobes are about -31 dB instead of -13 dB. The cost is a wider main lobe (about 1.5 times at -3 dB, twice null to null), so two close targets are harder to separate; the peak drops by 6 dB and the signal-to-noise ratio by about 1.8 dB.
2. *Why does a car moving away at 10 m/s show up at about -6 m/s here?* The phase step per loop is sampled every 120 us, so speeds wrap modulo 2 v_max = 16.2 m/s: 10 - 16.2 = -6.2 m/s. A tracker or a second chirp setting is needed to unwrap it.
3. *How do you remove still clutter, and what do you lose?* Subtract the mean over chirp loops in each range bin (a zero-Doppler notch). Anything moving very slowly, such as a person standing still and breathing, is suppressed too.

## 3. Angle from the virtual array, and the two-transmitter timing

Code: `src/radar_perception/mimo.py`; tests: `tests/test_mimo.py`; checks on real data: `scripts/check_angle.py`, `scripts/plot_angle.py`.

**Idea.** Each of the 2 transmitters is heard by the 4 receivers, so every range-Doppler cell holds 8 complex values. Placed in the right order they act like 8 receivers in a line, half a wavelength apart (the dataset's diagram shows TX1 giving phases 0 to 3 omega and TX2 giving 4 omega to 7 omega). A target at azimuth theta adds the same phase step omega = 2 pi d sin(theta) from one antenna to the next, so an FFT across the 8 values (zero padded to 256 points) gives an angle spectrum, and its peak gives the angle.

**Maths.**
- Spatial frequency of FFT bin b (centred): u = b / N_fft, and sin(theta) = u / d with d = 0.5 wavelengths.
- Resolution: about 2 / 8 rad = 14.3 degrees at boresight. Accuracy for one strong target is much finer than that, because the peak position of a clean single tone can be read far more precisely than its width.
- TDM timing: TX2 fires one chirp (60 us) after TX1. A target with Doppler frequency f_D has moved in between, which adds phase 2 pi f_D T_chirp to the 4 TX2 antennas. The textbook fix multiplies them by exp(-j 2 pi f_D T_chirp). If the speed wrapped by an odd number of 2 v_max, the true f_D differs by an odd multiple of 1 / Tc = 1 / (2 T_chirp), so the fix is off by pi; testing both (no wrap, wrap) and keeping the stronger angle peak tells whether the speed wrapped. On synthetic frames this recovers both the angle (within 1 degree) and the true speed of a 10 m/s target that shows up at -6.2 m/s.

**What the real data showed (2,065 moving labelled objects in two development sequences).**
- Antenna order TX1 first and positive angle = positive x match the labels; the swapped order is clearly worse.
- Against the labelled azimuth, the angles looked better without the correction (median difference 1.08 degrees) than with it. Version 1.0.0 concluded that the motion phase had been removed before publication. **That was wrong**, because it assumed that the labels are right about the angle.
- A check without labels (`scripts/check_tx_timing.py`, `src/radar_perception/tx_timing.py`): subtract the ordinary antenna-to-antenna phase step from the step between the two transmitter halves. What is left must grow with 2 pi f_D T_chirp if the motion phase is in the samples. Measured slope: 1.01 (0.93 to 1.05) on the tuning days, 0.99 (0.89 to 1.10) on the test day. The phase is there.
- A second check: receivers of one transmitter hear the same chirp, so an angle from them alone cannot contain the motion phase. Against it the uncorrected azimuth drifts by 0.78 (0.69 to 0.84) degrees per m/s, the corrected one by 0.07 (-0.01 to 0.12), and the labels by 0.71 (0.47 to 0.81). The labels lean like the uncorrected radar.
- Lesson: before using a reference to judge a method, check that the reference is independent of the thing being judged.

**Size of the effect.** 4 pi T_chirp / lambda = 0.19 rad per m/s of extra phase on one half of the array. The best straight phase line through such a step on 8 antennas tilts by about 0.67 degrees per m/s near boresight, close to what is measured.

**Design choice.** The textbook correction and the wrap test are in the code and tested on synthetic frames. The shipped settings keep `angle.tdm_correction: false` only because the published results were made that way (D22). Speed unwrapping is done by the tracker (position change over frames).

**Alternatives rejected.**
- Judging the correction by the labelled azimuth, as version 1.0.0 did: the labels share the error.
- The one-transmitter angle for the point cloud: free of the motion phase, but it uses 4 antennas instead of 8, so its resolution is half as good.
- A window across the 8 antennas: lower sidelobes, but the main lobe widens from about 14 to about 20 degrees, and with only 8 elements resolution is the scarcer resource.

**Questions and short answers.**
1. *Why does a TDM-MIMO radar need a Doppler correction before the angle FFT?* The transmitters fire at different times, so a moving target's phase has advanced between them; that extra phase on one block of virtual antennas bends the angle spectrum unless it is removed using the target's Doppler.
2. *How can the angle FFT reveal that a speed has wrapped?* With Tc = 2 T_chirp, a wrap by one full Doppler period changes the needed correction by exactly pi on the second transmitter's antennas; correcting with and without the extra pi and keeping the stronger peak picks the right case.
3. *Your angle resolution is 14 degrees, yet the angle differs from the labels by about 1 degree (median). How?* That difference is not an error measure here, because the labels lean like the radar. But an angle far finer than the resolution is possible: resolution is about separating two targets; accuracy for one strong target depends on signal-to-noise ratio, so the peak of a single clean tone can be located to a small fraction of the beamwidth.

## 4. CFAR detection and the point cloud

Code: `src/radar_perception/cfar.py`, `src/radar_perception/pointcloud.py`; tests: `tests/test_cfar.py`; runs: `scripts/run_detection.py`, `scripts/evaluate_detection.py`, `scripts/plot_detection.py`.

**Idea.** A fixed threshold fails on radar maps because the background level changes from place to place: strong near the radar and along the zero-speed line (walls, parked cars, ground), weak elsewhere. CFAR sets each cell's threshold from its own neighbourhood: a ring of training cells around the cell under test, with a guard band between them so the target's own spread does not count as background. The threshold is a factor alpha times the background estimate, and alpha is chosen so that, in pure noise, a cell crosses it with a fixed probability (here 1e-5 per cell).

**Maths.**
- Each cell is the power summed over 8 antenna channels. In receiver noise each channel is complex Gaussian, so the sum is Gamma(8) distributed (for one channel it would be exponential).
- CA-CFAR (cell averaging) uses the mean of the N training cells. The ratio of a noise cell to that mean follows an F(16, 16 N) distribution, so alpha is its upper quantile: `scipy.stats.f.isf(pfa, 16, 16 N)`.
- OS-CFAR (ordered statistic) uses the k-th smallest training cell, k = 0.75 N. The k-th smallest of N noise cells sits at a quantile that follows a Beta(k, N - k + 1) distribution, so Pfa(alpha) = E[P(X > alpha Z_k)] is a one-dimensional integral; alpha is found by root-finding. A test checks it against the exact product formula for exponential noise, and Monte Carlo tests check both detectors at their design rate.
- Window used here: guard 2 range cells and 4 Doppler cells each side, then 6 range and 8 Doppler training cells, N = 380. The Doppler axis wraps around (speeds alias), so training windows wrap along it; along range the map is mirrored at the ends.
- Peak grouping keeps only cells that are the largest in their 3 x 3 neighbourhood, so one target gives one point rather than a blob.
- Each detection gets its angle from the 8-antenna FFT (section 3), then x = r sin(theta), y = r cos(theta).

**Why OS is the candidate improvement.** In CA-CFAR a strong target inside the training ring raises the mean and can push a weak neighbour below threshold (masking). A pedestrian next to a car is exactly that case, and human micro-Doppler spreads a person over many Doppler cells, which also leaks into neighbours' training rings. OS-CFAR ignores the top quarter of the training cells, so a few strong ones barely move it. The test `test_os_finds_a_weak_target_that_ca_misses_next_to_a_strong_one` shows the effect on a synthetic map.

**Limits of the noise model.** The Hann windows make neighbouring cells correlated, and real clutter is not Gaussian, so the false-alarm rate on real data is not exactly 1e-5. It is not measured directly here, because unlabelled real objects (walls, poles, parked cars) cannot be told apart from false alarms. The evaluation reports, instead, moving detections that are not near any labelled object, an upper bound on moving false alarms.

**Questions and short answers.**
1. *Why a guard band?* A target spreads over several cells (window main lobe, object size, micro-Doppler). Without guard cells that spread lands in the training ring and raises the target's own threshold.
2. *When does CA-CFAR fail and what fixes it?* Next to another strong target (masking) and at clutter edges. OS-CFAR (an order statistic instead of the mean) resists both; GO/SO-CFAR (larger or smaller of the two half-window means) is a cheaper fix for edges.
3. *How do you set the threshold factor for a sum of 8 channels?* From the distribution of the sum: Gamma(8) for noise, so for CA the cell-to-mean ratio is F(16, 16 N) and alpha is its quantile at the target false-alarm probability; for OS integrate over the order statistic's Beta distribution.

**Results on the two development sequences** (E1, E2 in `EXPERIMENTS.md`): CA-CFAR found 99.5 % of the 2,885 labelled objects and OS-CFAR all of them; OS gave 45.7 points per frame against 37.0 and took about 200 ms per frame against 28 ms. With at most three labelled objects per frame, masking is rare here; the busier validation scenes decide whether OS is worth its cost. Figures: `reports/figures/detection_recall_vs_range.png`, `reports/figures/cfar_frame_2019_04_30_mlms000_89.png`.

## 5. The radar's own speed from still objects

Code: `src/radar_perception/egomotion.py`; tests: `tests/test_egomotion.py`; run: `scripts/check_egomotion.py`.

**Idea.** When the radar moves, the whole still world appears to move towards it. A still object at azimuth theta, seen from a radar moving with velocity (v_x, v_y), has radial speed v_r = -(v_x sin(theta) + v_y cos(theta)). Plotting the detections of one frame as radial speed against azimuth, the still world lies on that curve (a cosine for straight-ahead driving) and moving objects lie off it. Fitting the curve gives the radar's own velocity without any wheel or GPS sensor, and tells which detections are still.

**Maths.** Two unknowns (v_x, v_y), one linear equation per detection: least squares. Moving objects would pull a plain least-squares fit, so RANSAC is used: solve exactly from a random pair of detections, count how many detections agree within 0.15 m/s, keep the best of 200 tries, then refit by least squares on the agreeing detections.

**On this data.** Both development sequences are recorded from a parked radar: the fitted own speed is 0.000 m/s (median) with the 95th percentile at 0.025 and 0.034 m/s (`reports/checks/ego_speed_by_sequence.csv`, `reports/figures/ego_speed.png`). A few frames reach 0.3 m/s while a car fills the view and RANSAC briefly fits it. The check runs again on every sequence once all are downloaded; if all are parked, motion compensation is not needed for this dataset, and the estimator stays as a check and for moving-platform data.

**Alternatives rejected.**
- Plain least squares on all detections: moving objects, which are what this project cares about, would bias it.
- Assuming the platform is parked because the paper mentions a curbside set-up: the paper also mentions a driven platform, and the sequence names do not say which is which, so it is measured.

**Questions and short answers.**
1. *How can a radar measure its own speed?* Still objects at different azimuths show radial speeds -(v_x sin(theta) + v_y cos(theta)); fitting that curve to a frame's detections gives (v_x, v_y).
2. *Why RANSAC?* Moving objects are outliers to the still-world model; RANSAC fits the model most detections agree with and ignores the rest, as long as still detections are the majority.
3. *When does this fail?* When few still objects are seen (open road, empty field), when they all lie at nearly the same angle (the 2 x 2 system becomes ill-conditioned), or when moving objects dominate the frame.

## 6. Grouping points into objects (DBSCAN)

Code: `src/radar_perception/cluster.py`; tests: `tests/test_cluster.py`; runs: `scripts/run_clustering.py`, `scripts/plot_clustering.py`.

**Idea.** One person or car gives several detections per frame (different body parts, wheels, edges). DBSCAN joins detections that are within eps of each other, directly or through a chain, and needs min_samples points to form a cluster, so isolated stray points are dropped. It does not need the number of objects in advance, which is unknown in traffic.

**The distance.** Plain: sqrt(dx^2 + dy^2). Speed-aware: sqrt(dx^2 + dy^2 + (w dv)^2), with w in metres per m/s, so two people side by side walking in opposite directions are far apart even if close in space. Speed wraps at +-8.11 m/s, so dv is measured on a circle: a car's points at +7.9 and -7.9 m/s are 0.42 m/s apart, not 15.8. The distance matrix is built by hand and passed to scikit-learn's DBSCAN as "precomputed".

**Scoring.** Cluster centres (power-weighted) are matched one-to-one to labelled box centres with the Hungarian method, inside a gate of 1 m plus half the box diagonal (a car is seen at its near surface, metres from its centre). Splits (extra clusters inside a label's gate) and merges (a label swallowed by a neighbour's cluster) are counted separately, because a tracker copes with them differently.

**What the data said** (E3, E4): plain DBSCAN with eps 0.75 m and at least 2 points found 93.7 % of moving objects with 3.9 % merges; adding speed did not help on these scenes, because people are rarely next to each other here and a walking person's limbs spread their own speed over a few m/s. The eps trade-off is in `reports/figures/clustering_tradeoff.png`.

**Alternatives rejected.**
- k-means: needs the number of objects and assumes round, similar-sized groups.
- Connecting points by a fixed grid cell: simple, but objects on a cell border are cut in two.
- A large speed weight: splits people into limb pieces.

**Questions and short answers.**
1. *Why DBSCAN for radar points?* The number of objects is unknown, clusters have odd shapes, and there are stray points; DBSCAN handles all three with two parameters.
2. *How would you stop two pedestrians walking past each other from merging?* Add speed to the distance (with a circular difference across the wrap), use a smaller eps, or let the tracker split them using their predicted positions.
3. *Splits or merges, which is worse for a tracker?* Usually merges: a split leaves extra pieces that gating and track confirmation can absorb, while a merge loses an object until the two separate again.

## 7. Multi-object tracking

Code: `src/radar_perception/tracker.py`; tests: `tests/test_tracker.py` (incl. the Stone Soup comparison); runs: `scripts/run_tracking.py`, `scripts/plot_tracking.py`.

**Idea.** Clusters in each frame are noisy and anonymous. A tracker turns them into objects with an identity, a smoothed position and a velocity, and keeps an object alive through a missed frame. Each frame: predict every track forward, decide which cluster belongs to which track, update, then start, confirm or delete tracks.

**Maths.**
- State [px, py, vx, vy], constant velocity: px' = px + vx dt. Process noise from white acceleration with spectral density q: per axis Q = q [[dt^3/3, dt^2/2], [dt^2/2, dt]].
- Measurement [px, py, v_r] with v_r = (px vx + py vy) / r. The speed row is nonlinear, so it is linearised at the prediction (extended Kalman filter): dv_r/dvx = px / r, dv_r/dvy = py / r, dv_r/dpx = vx / r - v_r px / r^2, and the same for py.
- Position noise comes from range and angle errors mapped to x-y: R = J diag(sigma_r^2, sigma_theta^2) J', so a far object's noise is stretched sideways.
- Gate: Mahalanobis distance nu' S^-1 nu below the 99 % chi-square value for 3 degrees of freedom (11.34). Assignment: Hungarian method on those distances (global nearest neighbour).
- Speed wrap: the speed innovation is taken on the circle, wrap(z - h) into [-8.11, 8.11), so a track moving at 10 m/s agrees with a measured -6.2 m/s, and its positions decide which is true.
- Track management: tentative until 5 hits in the first 8 frames, then confirmed; deleted after 8 missed frames.

**Checked against a reference.** One predict-and-update step of my filter on positions gives the same state and covariance as Stone Soup's KalmanPredictor and KalmanUpdater (UK Dstl's open tracking framework) to 1e-10. The radial-speed row is checked separately, against numerical derivatives.

**What the data said** (E5 to E8): identities hold far better than with frame-to-frame nearest neighbour (ID switches 133 to 27, IDF1 0.387 to 0.609), MOTA rose from 0.329 to 0.580 once coasting tracks were no longer reported and confirmation was stricter, and speeds beyond the limit came out within 1.5 m/s (median) instead of 14.7 m/s.

**Alternatives rejected.**
- Nearest neighbour without a filter (the baseline): no prediction, so crossing objects swap IDs and every noisy jump starts a new ID.
- JPDA or multiple-hypothesis tracking: better in dense clutter, but more complex than needed for at most a few objects per frame here; a possible later comparison.
- An interacting multiple-model filter (walk, turn, stop): useful for manoeuvring cars; kept for later.

**Questions and short answers.**
1. *Why gate before assigning?* To keep impossible pairs out of the assignment; without a gate the Hungarian method would pair a track with any cluster, however far.
2. *How does adding radial speed help a tracker?* It measures one velocity component directly each frame instead of waiting for positions to change, which settles the velocity sooner and helps tell close objects apart by speed.
3. *Your radar's speed wraps at 8.1 m/s. How does your tracker handle a car at 10 m/s?* The speed innovation is computed on the circle, so the wrapped measurement still fits the true speed; a new detection near the limit starts tracks at both its measured speed and its alias, and the one whose positions fit survives.

**On all twelve tuning-day sequences** (E9 to E11): OS-CFAR finds 99.3 % of moving objects against 98.2 % for CA, and it also leads when a moving point is required (0.969 against 0.945). The largest gap, cyclists at 10 to 15 m (94.9 % against 85.5 %), looked like masking but is made by the scoring gate: CA-CFAR had the moving cyclist just outside it (E19). Lesson: look at the single frames behind a difference before explaining it. Clustering was then chosen by the tracker's result rather than by clustering scores (eps 1.0 m, D16), and the Kalman tracker with speed reaches MOTA 0.512 and IDF1 0.570 against 0.311 and 0.361 for the nearest-neighbour baseline on the same clusters, with 163 ID switches against 407 (`reports/tracking/tuning_12seq_eps1.0/summary.csv`). That baseline has no track management; with the same confirmation and deletion rules, nearest neighbour reaches IDF1 0.551 with 121 switches (E18).

## 8. Telling pedestrians, cyclists and cars apart

Code: `src/radar_perception/features.py`; tests: `tests/test_features.py`; runs: `scripts/build_track_dataset.py`, `scripts/train_classifier.py`.

**Idea.** A track already knows where an object is and how fast it moves. Its class shows in its size (a car spreads over metres, a person over less than one), its speed, and its micro-Doppler: a walker's arms and legs move faster and slower than the body, a cyclist's legs and wheels add their own speeds, a car body is rigid. Each track is cut into 1 s windows, and each window is classified.

**Maths.**
- Beamforming: with the virtual-antenna snapshot x (8 values) of a range-Doppler cell and the phases a target at azimuth theta would produce, a_n = exp(j 2 pi d n sin(theta)), the beam output y = a^H x / 8 adds a target at theta in phase and others out of phase. Doing this for every Doppler bin around the track's range gives that object's own Doppler spectrum.
- Still clutter is removed before the Doppler FFT (mean over chirp loops subtracted), so the zero-speed line does not dominate every profile.
- Window features: mean absolute radial speed, mean and spread of ground speed (from the Kalman velocity), cluster Doppler spread, points, extent, range-corrected power (power + 40 log10 r, since echo power falls with r^4), and the micro-Doppler bandwidth within 10 and 20 dB of the peak.
- Random forest: many decision trees on random subsets of windows and features, majority vote; class weights balance the rare car windows.
- CNN: three convolution layers over time x speed, global average pooling, a linear layer; trained with class-weighted cross-entropy, and the speed axis mirrored at random (and averaged over both directions at prediction) so moving towards or away does not matter.

**What the data said** (E12, E13): the random forest reaches macro-F1 0.637 per window (0.559 per track) on the validation day; the CNN 0.497 (0.449) because it overfits 47 training tracks. Size and speed carry most of the forest's decisions; cyclists are the hardest class (often called pedestrians).

**Alternatives rejected or deferred.**
- Classifying each frame on its own: one frame of a few points says little; a second of motion says much more.
- Random train/test split of windows: windows of one track would land on both sides and inflate the score; days are kept apart.
- A larger network: with this little data it would overfit more, not less.

**Questions and short answers.**
1. *Why split by recording day rather than at random?* Windows from one track, or one scene, are near copies; a random split puts copies on both sides and measures memory, not generalisation.
2. *Why did the CNN lose to the random forest here?* Few independent training examples (47 tracks); the CNN learns scene-specific texture, while the forest's physical features (size, speed) transfer to a new day.
3. *What is micro-Doppler and how do you isolate one object's?* The extra Doppler from parts moving relative to the body (limbs, wheels); isolate it by taking the object's range bins and beamforming towards its azimuth before looking at the Doppler spectrum.

**Two fixes tried for the CNN, one at a time (E14, E15).** Scaling each micro-Doppler frame to its noise floor instead of its peak made it worse (0.415); choosing the training length on a held-out tuning day picked 1 epoch, because the two tuning days hold very different classes, and the untrained network called everything a cyclist (0.176). Lesson: when a model swings between classes from run to run, the limit is the amount and spread of training data, and no training trick fixes that; the physically meaningful features (size, speed) in a small model were the robust choice here.

4. *(extra)* *Your CNN lost to a random forest. What would you do next?* Get more independent training tracks (other days, other sites), pre-train on a larger micro-Doppler dataset or on simulated micro-Doppler, and validate on held-out data whose class mix matches the target; only then compare architectures.

## 9. Scoring the system honestly

Code: `scripts/evaluate_detection.py`, `scripts/run_tracking.py`, `scripts/summarise_final.py`, `scripts/freeze_settings.py`; settings in `configs/pipeline.yaml` (evaluation) and `configs/split.yaml`.

**Idea.** A score is only worth something if the system could not have seen the answers. Three things make these scores trustworthy: the days are kept apart, every match between the system and the labels follows a fixed rule, and the uncertainty is reported along with the number.

**Maths.**
- Detection: a labelled object is found in a frame if a detection lies within 1 m in range and 10 degrees in angle of it. Recall = found / labelled. False alarms are hard to count, because moving things nobody labelled are real; moving detections far from any label are counted as an upper bound instead.
- Track-to-label matching: a track matches a labelled box when its centre is within 1 m plus half the box diagonal (a radar sees a car's near surface, not its centre). Per frame, py-motmetrics pairs tracks and labels by the Hungarian method on those distances, preferring to keep last frame's pairs.
- MOTA = 1 - (misses + false tracks + ID switches) / labelled objects, summed over all frames. It can go below zero when false tracks outnumber the labelled objects.
- IDF1 = 2 IDTP / (2 IDTP + IDFP + IDFN): one global best pairing of whole tracks with whole labelled tracks, then the share of frames where the identity is right. MOTA rewards finding objects in each frame; IDF1 rewards keeping the same identity over time.
- Ignore zones: labelled motorbikes, buses, trucks and class code 1 are not among the three classes; a track on one of them is neither a hit nor a false track.
- 95 % intervals by the bootstrap: resample the 5 recordings (or the 18 tracks) with replacement 2,000 times, recompute the metric from the pooled raw counts each time, and take the 2.5th and 97.5th percentiles. Recordings, not frames, are resampled, because frames in one recording are strongly correlated.
- Frozen settings: before the test day was touched, `freeze_settings.py` wrote the SHA-256 of every config, every module and the scoring scripts to `reports/final/frozen_settings.txt`; the fingerprints were checked unchanged just before the run.

**What the data said** (E16, E17): the validation day was much harder than the tuning days (busier scenes, parked labelled cars, labels skipping frames), and one test recording has a wrong labelled direction (E19). The bootstrap intervals show this directly: with 5 recordings, one bad recording stretches the test-day MOTA interval to [-1.739, 0.736]. The headline keeps that recording; the result without it is reported separately and marked as decided after seeing the result.

**Alternatives rejected.**
- Random split of frames or windows: neighbouring frames are near copies, so the score would measure memory.
- Reporting only the best of several test runs: the published results are the first and only run of the chain on the test day. The controls of E18 are a second scoring and are marked as one; anything tuned after seeing the day would not be a test.
- Normal-approximation intervals (mean plus or minus 1.96 standard errors): with 5 recordings and a ratio metric they can be badly wrong; the bootstrap needs no such assumption.

**Questions and short answers.**
1. *MOTA is 0.26 but IDF1 is 0.48 on your test day. What does that tell you?* MOTA is pulled down by false tracks and misses in each frame (one recording alone has MOTA -3.42); IDF1 asks whether matched tracks keep their identity, and they mostly do. Report both, since they measure different things.
2. *Why do you resample recordings rather than frames for the confidence interval?* Frames inside one recording share the scene, people and errors, so they are not independent; resampling frames would make the interval far too narrow.
3. *How do you prove you did not tune on the test set?* The split is fixed by day before any tuning, every setting and script is fingerprinted before the test day is scored, and anything done afterwards (leaving out the mislabelled recording, the two controls of E18) is reported separately as such.
