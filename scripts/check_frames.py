"""Check every raw radar frame of the downloaded sequences.

For each sequence in data/raw with a radar_raw_frame folder, reads all frames and writes one
row to reports/data/sequence_summary.csv: frame count, index range and gaps, MAT version,
variable name, array shape and type, whether the samples are complex and whole numbers,
amplitude statistics, non-finite values, and how radar frames, label files and camera images
line up by frame index.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

from radar_perception.frames import frame_index, jpeg_size, load_frame, mat_header

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
OUT = REPO / "reports" / "data" / "sequence_summary.csv"


def gaps(indices: list[int]) -> int:
    return (max(indices) - min(indices) + 1) - len(set(indices)) if indices else 0


def check_sequence(seq_dir: Path) -> dict:
    radar = sorted((seq_dir / "radar_raw_frame").glob("*.mat"), key=frame_index)
    labels = {frame_index(p) for p in (seq_dir / "text_labels").glob("*.csv")}
    images = sorted((seq_dir / "images_0").glob("*.jpg"), key=frame_index)
    radar_idx = [frame_index(p) for p in radar]
    image_idx = {frame_index(p) for p in images}

    name0, first = load_frame(radar[0])
    shapes, dtypes, names = set(), set(), set()
    nonfinite_frames = 0
    integer_valued = True
    max_abs = 0.0
    rms = []
    for path in radar:
        name, x = load_frame(path)
        names.add(name)
        shapes.add(x.shape)
        dtypes.add(str(x.dtype))
        if not np.all(np.isfinite(x)):
            nonfinite_frames += 1
            continue
        parts = (x.real, x.imag) if np.iscomplexobj(x) else (x,)
        integer_valued &= all(np.array_equal(p, np.round(p)) for p in parts)
        max_abs = max(max_abs, float(np.max(np.abs(x))))
        rms.append(float(np.sqrt(np.mean(np.abs(x) ** 2))))

    width, height = jpeg_size(images[0]) if images else (0, 0)
    return {
        "sequence": seq_dir.name,
        "radar_frames": len(radar),
        "first_frame": min(radar_idx),
        "last_frame": max(radar_idx),
        "missing_in_range": gaps(radar_idx),
        "mat_header": mat_header(radar[0])[:40],
        "variable": ";".join(sorted(names)),
        "shape": ";".join(str(s) for s in sorted(shapes)),
        "dtype": ";".join(sorted(dtypes)),
        "complex": bool(np.iscomplexobj(first)),
        "whole_number_samples": integer_valued,
        "max_abs_sample": round(max_abs, 3),
        "median_frame_rms": round(float(np.median(rms)), 3) if rms else "",
        "nonfinite_frames": nonfinite_frames,
        "label_files": len(labels),
        "images": len(images),
        "image_size": f"{width}x{height}",
        "radar_without_label": len(set(radar_idx) - labels),
        "label_without_radar": len(labels - set(radar_idx)),
        "radar_without_image": len(set(radar_idx) - image_idx),
        "image_without_radar": len(image_idx - set(radar_idx)),
    }


def main() -> int:
    seqs = sorted(p.parent for p in RAW.glob("*/radar_raw_frame"))
    if not seqs:
        print("no radar frames found; download a sequence first")
        return 1
    rows = []
    for seq_dir in seqs:
        row = check_sequence(seq_dir)
        rows.append(row)
        print(", ".join(f"{k}={v}" for k, v in row.items()))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
