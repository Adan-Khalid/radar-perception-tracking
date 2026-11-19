"""Recheck the radar-to-label frame offset using moving objects of every class.

Uses the per-frame moving-energy range profiles cached by scripts/check_sync.py. For each
offset, every labelled object moving faster than 1 m/s is matched to the nearest radar peak
in range (local maxima 12 dB above the frame's median). Faster objects (cyclists, cars) move
several centimetres per frame, so they pin the offset down better than a walking person.

Output: reports/checks/offset_by_class.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from radar_perception.cube import ProcessingConfig, range_axis_m
from radar_perception.labels import (
    group_by_frame,
    label_range_m,
    range_rates,
    read_sequence_labels,
)
from radar_perception.radar_config import RadarConfig

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
CACHE = REPO / "data" / "cache"
OUT = REPO / "reports" / "checks" / "offset_by_class.csv"
LAGS = range(-10, 7)
MIN_RATE = 1.0
PEAK_DB = 12.0
MAX_RANGE_M = 28.0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sequences", nargs="+")
    args = ap.parse_args(argv)
    cfg = RadarConfig.from_yaml(REPO / "configs" / "radar.yaml")
    pc = ProcessingConfig.from_yaml(REPO / "configs" / "pipeline.yaml")
    fps = 1.0 / cfg.frame_period_s
    r_axis = range_axis_m(cfg, pc)
    valid = (r_axis >= pc.min_range_m) & (r_axis <= MAX_RANGE_M)

    errors = defaultdict(list)  # (lag, class) -> abs errors
    for seq in args.sequences:
        cache = np.load(CACHE / f"range_time_{seq}.npz")
        frames, power = cache["frame"], cache["power_db"]
        peaks = []
        for p in power:
            q = np.where(valid, p, -np.inf)
            idx, _ = find_peaks(q, height=np.median(p[valid]) + PEAK_DB)
            peaks.append(r_axis[idx])
        _, objects = read_sequence_labels(RAW / seq / "text_labels")
        by_frame = group_by_frame(objects)
        rates = range_rates(objects, fps)
        for lag in LAGS:
            for k, f in enumerate(frames):
                for o in by_frame.get(int(f) + lag, []):
                    rate = rates.get((o.uid, o.frame))
                    if rate is None or abs(rate) < MIN_RATE or len(peaks[k]) == 0:
                        continue
                    err = float(np.min(np.abs(peaks[k] - label_range_m(o))))
                    errors[(lag, o.class_name)].append(err)
                    errors[(lag, "all moving")].append(err)

    rows = []
    for (lag, cls), e in sorted(errors.items()):
        e = np.asarray(e)
        rows.append(
            {
                "label_frame_offset": lag,
                "class": cls,
                "objects": len(e),
                "median_abs_error_m": round(float(np.median(e)), 3),
                "share_within_0p3_m": round(float(np.mean(e <= 0.3)), 3),
            }
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for cls in sorted({r["class"] for r in rows}):
        sub = [r for r in rows if r["class"] == cls]
        best = min(sub, key=lambda r: r["median_abs_error_m"])
        at0 = next(r for r in sub if r["label_frame_offset"] == 0)
        print(
            f"{cls:11s} best offset {best['label_frame_offset']:+d}: "
            f"{best['median_abs_error_m']:.3f} m ({best['objects']} objects); "
            f"offset 0: {at0['median_abs_error_m']:.3f} m"
        )
    print(f"wrote {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
