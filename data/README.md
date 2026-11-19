# Getting the data

The recordings are not stored in this repository. They come from:

Gao, Luo, Xing, Roy, Liu, "Raw ADC Data of 77GHz MMWave radar for Automotive Object Detection", IEEE Dataport, 2022, doi 10.21227/xm40-jx59. Licence: CC BY 4.0.

The whole archive (`Automotive.zip`, 15,798,165,115 bytes, 26.1 GB unpacked) does not need to be downloaded. The script below reads the zip's directory and fetches only what you ask for, checking every file against the CRC-32 stored in the zip.

From the repository root:

```powershell
uv sync --group dev
uv run python scripts/download_sequences.py --list                   # writes reports/data/archive_listing.csv
uv run python scripts/download_sequences.py --labels-only --all      # label files of all 22 sequences (small)
uv run python scripts/download_sequences.py --sequences 2019_04_09_pms1000   # one full sequence (about 0.7 GB packed, 1.2 GB unpacked)
```

Files land in `data/raw/<sequence>/` with `images_0/`, `radar_raw_frame/` and `text_labels/`, plus a `manifest_<labels|full>.csv` listing size, CRC-32 and SHA-256 of every file. A one-line record of each download is appended to `reports/data/downloads.csv`.

Source of the archive: the Google Drive link in https://github.com/Xiangyu-Gao/Raw_ADC_radar_dataset_for_automotive_object_detection (no sign-in needed). The same file is on IEEE DataPort, which needs a subscription.
