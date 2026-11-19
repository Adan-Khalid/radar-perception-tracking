# Cross-checking one frame in MATLAB

The Python chain is checked against an independent MATLAB implementation of the same steps on one real frame: range FFT, Doppler FFT, the range-Doppler map, and the angle of the strongest moving object. The MATLAB script uses base MATLAB only, so it runs in the free MATLAB Online tier.

## Files

| File | Where it comes from |
| --- | --- |
| `matlab/crosscheck_frame.m` | this repository |
| `000089.mat` | `data/raw/2019_04_30_mlms000/radar_raw_frame/000089.mat` (after `scripts/download_sequences.py --sequences 2019_04_30_mlms000`) |
| `python_2019_04_30_mlms000_89.mat` | `reports/crosscheck/`, written by `uv run python scripts/export_crosscheck.py` |

## Steps

1. Open MATLAB Online at https://matlab.mathworks.com and sign in.
2. In the Files panel, make a folder (for example `radar_crosscheck`) and upload the three files into it.
3. Open the folder, open `crosscheck_frame.m` and press Run.
4. Take one screenshot showing the figure and the Command Window text.
5. Download `crosscheck_result.txt` and `crosscheck_rd_map.png` from the folder, and save them with the screenshot in `reports/crosscheck/` (screenshot name: `matlab_online_crosscheck.png`).

## What to expect

The two maps should agree to floating-point precision (differences around 1e-10 dB or smaller), the strongest moving cell should be the same bin in both (Python reports range bin 37 and Doppler bin 245, counted from 1: 8.03 m, +7.44 m/s), and the angle should match (-6.3 degrees). A larger difference means one of the two chains differs in a step (window, mean removal, FFT length, shift or antenna order), which is then worth finding.

The run takes well under a minute, inside the free tier's 15-minute limit.
