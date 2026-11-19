%% Cross-check of one radar frame: MATLAB against the Python pipeline
% Recomputes the range-Doppler map and the angle of the strongest moving object from the raw
% samples, using base MATLAB only (runs in the free MATLAB Online tier), and compares them with
% the numbers exported by scripts/export_crosscheck.py.
%
% Put these three files in one MATLAB Drive folder and run this script there:
%   crosscheck_frame.m                 this file
%   000089.mat                         raw frame, from data/raw/2019_04_30_mlms000/radar_raw_frame/
%   python_2019_04_30_mlms000_89.mat   from reports/crosscheck/
% It writes crosscheck_result.txt and crosscheck_rd_map.png in the same folder.

frameFile = "000089.mat";
pythonFile = "python_2019_04_30_mlms000_89.mat";

%% Radar settings (configs/radar.yaml)
c = 299792458;          % speed of light, m/s
f0 = 77e9;              % start frequency, Hz
S = 21e12;              % chirp slope, Hz/s
fs = 4e6;               % complex sample rate, Hz
Tchirp = 60e-6;         % one transmitter's chirp, s
nTx = 2;                % transmitters taking turns
lambda = c / f0;
Tloop = nTx * Tchirp;   % time between chirps of the same transmitter
minRange = 1.0;         % m, ignore the antenna leakage region
minSpeed = 0.3;         % m/s, slower counts as still
nAngle = 256;           % angle FFT length
spacing = 0.5;          % antenna spacing in wavelengths

%% Raw samples
raw = load(frameFile);
adc = raw.adcData;                      % samples x loops x receivers x transmitters
[nS, nL, ~, ~] = size(adc);

%% Range FFT: remove each chirp's mean, periodic Hann window, FFT along the samples
wRange = 0.5 - 0.5 * cos(2 * pi * (0:nS-1)' / nS);
R = fft((adc - mean(adc, 1)) .* wRange, nS, 1);

%% Doppler FFT: periodic Hann window along the loops, FFT, zero speed in the centre
wDoppler = 0.5 - 0.5 * cos(2 * pi * (0:nL-1) / nL);
D = fftshift(fft(R .* wDoppler, nL, 2), 2);

%% Power summed over the 8 antenna channels
P = sum(abs(D).^2, [3 4]);
PdB = 10 * log10(max(P, 1e-12));

rangeAxis = (0:nS-1)' * fs / nS * c / (2 * S);
dopplerHz = ((0:nL-1) - floor(nL / 2)) / (nL * Tloop);
speedAxis = dopplerHz * lambda / 2;     % positive = moving away (checked on the data)

%% Strongest moving cell
Pm = P;
Pm(rangeAxis < minRange, :) = -Inf;
Pm(:, abs(speedAxis) < minSpeed) = -Inf;
[~, idx] = max(Pm(:));
[ri, di] = ind2sub(size(Pm), idx);

%% Angle at that cell: TX1's 4 antennas, then TX2's (column order of the 4 x 2 snapshot)
snapshot = squeeze(D(ri, di, :, :));
virtualArray = snapshot(:);
A = fftshift(fft(virtualArray, nAngle));
AdB = 10 * log10(max(abs(A).^2, 1e-12));
u = ((0:nAngle-1) - nAngle / 2) / nAngle / spacing;
angleAxis = asind(max(min(u, 1), -1));
[~, ai] = max(AdB);

%% Compare with Python
py = load(pythonFile);
inView = rangeAxis >= minRange;
mapDiff = abs(PdB(inView, :) - py.rd_db(inView, :));
angleDiff = abs(AdB(:) - py.angle_spectrum_db(:));

report = [
    sprintf("Frame: %s", frameFile)
    sprintf("Largest difference in the range-Doppler map: %.3g dB", max(mapDiff(:)))
    sprintf("Strongest moving cell, MATLAB: range bin %d (%.2f m), Doppler bin %d (%+.2f m/s)", ...
        ri, rangeAxis(ri), di, speedAxis(di))
    sprintf("Strongest moving cell, Python: range bin %d (%.2f m), Doppler bin %d (%+.2f m/s)", ...
        py.peak_range_bin, py.peak_range_m, py.peak_doppler_bin, py.peak_speed_m_per_s)
    sprintf("Angle, MATLAB: %+.2f deg; Python: %+.2f deg", angleAxis(ai), py.peak_angle_deg)
    sprintf("Largest difference in the angle spectrum: %.3g dB", max(angleDiff))
    sprintf("MATLAB release: %s", version)
];
fprintf("%s\n", report);
fid = fopen("crosscheck_result.txt", "w");
fprintf(fid, "%s\n", report);
fclose(fid);

%% Figure for the screenshot
figure(Color="w", Position=[100 100 760 480]);
imagesc(speedAxis, rangeAxis, PdB);
axis xy;
colormap(flipud(gray));
cb = colorbar;
cb.Label.String = "Power (dB, relative)";
clim([median(PdB(:)) + 3, max(PdB(:))]);
hold on;
plot(speedAxis(di), rangeAxis(ri), "o", MarkerSize=12, LineWidth=1.5, Color=[0.38 0.31 0.84]);
hold off;
xlabel("Radial speed (m/s), positive = moving away");
ylabel("Range (m)");
title(sprintf("Range-Doppler map in MATLAB, %s; map matches Python within %.2g dB", ...
    frameFile, max(mapDiff(:))));
exportgraphics(gcf, "crosscheck_rd_map.png", Resolution=150);
