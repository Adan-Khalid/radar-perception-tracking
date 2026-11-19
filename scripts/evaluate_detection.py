"""Score the CFAR point clouds against the labelled objects (development sequences).

A labelled object counts as found in a frame if at least one detection lies within the range
and angle gates of configs/pipeline.yaml (evaluation section). Detections that are moving
(|speed| >= 0.3 m/s) and not near any labelled object are counted per frame: they are either
false alarms or real moving things nobody labelled, so this is an upper bound on false alarms.

Inputs: data/cache/points_<sequence>_<method>.npz from scripts/run_detection.py.
Outputs in reports/detection/<tag>/:
- recall_by_range.csv: recall per method, class, motion and range band
- summary.csv: per method: points per frame, unexplained moving points, recall, run time
- range_offset_by_class.csv: signed range offset of the closest detection in the angle gate
- recall_by_sequence.csv: objects and found per method, sequence, class and motion
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import yaml

from radar_perception.cube import ProcessingConfig
from radar_perception.labels import (
    MAIN_CLASSES,
    group_by_frame,
    label_azimuth_deg,
    label_range_m,
    range_rates,
    read_sequence_labels,
)
from radar_perception.radar_config import RadarConfig

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
CACHE = REPO / "data" / "cache"
OUT = REPO / "reports" / "detection"
METHODS = ("ca", "os")
BANDS = [(1, 5), (5, 10), (10, 15), (15, 20), (20, 28)]
OFFSET_WINDOW_M = 3.0


def median_ms(arrays: list, key: str) -> float:
    return round(float(np.median(np.concatenate([a[key] for a in arrays]))) * 1e3, 1)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.relative_to(REPO)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sequences", nargs="+")
    ap.add_argument("--tag", default="default", help="results go to reports/detection/<tag>/")
    args = ap.parse_args(argv)
    out_dir = OUT / args.tag
    cfg = RadarConfig.from_yaml(REPO / "configs" / "radar.yaml")
    pc = ProcessingConfig.from_yaml(REPO / "configs" / "pipeline.yaml")
    with open(REPO / "configs" / "pipeline.yaml", encoding="utf-8") as f:
        ev = yaml.safe_load(f)["evaluation"]
    gate_r, gate_a = float(ev["range_gate_m"]), float(ev["angle_gate_deg"])
    moving_rate = float(ev["moving_label_rate_m_per_s"])
    fps = 1.0 / cfg.frame_period_s

    objects_rows, frame_rows = [], []
    for seq in args.sequences:
        _, objects = read_sequence_labels(RAW / seq / "text_labels")
        by_frame = group_by_frame(objects)
        rates = range_rates(objects, fps)
        for method in METHODS:
            d = np.load(CACHE / f"points_{seq}_{method}.npz")
            frames = np.unique(d["frame"])
            all_frames = np.arange(int(d["frame"].min()), int(d["frame"].max()) + 1)
            for k in all_frames:
                sel = d["frame"] == k
                r, a, v = d["range_m"][sel], d["angle_deg"][sel], d["speed_m_per_s"][sel]
                explained = np.zeros(len(r), dtype=bool)
                for o in by_frame.get(int(k) + pc.label_frame_offset, []):
                    rl, al = label_range_m(o), label_azimuth_deg(o)
                    in_angle = np.abs(a - al) <= gate_a
                    in_gate = in_angle & (np.abs(r - rl) <= gate_r)
                    explained |= in_gate
                    near = in_angle & (np.abs(r - rl) <= OFFSET_WINDOW_M)
                    offset = (
                        float(r[near][np.argmin(np.abs(r[near] - rl))] - rl) if near.any() else None
                    )
                    rate = rates.get((o.uid, o.frame))
                    objects_rows.append({
                        "sequence": seq, "method": method, "radar_frame": int(k),
                        "class": o.class_name, "range_m": rl,
                        "moving": rate is not None and abs(rate) >= moving_rate,
                        "found": bool(in_gate.any()), "offset_m": offset,
                    })  # fmt: skip
                moving = np.abs(v) >= pc.min_speed_m_per_s
                frame_rows.append({
                    "sequence": seq, "method": method, "radar_frame": int(k),
                    "points": int(sel.sum()), "moving_points": int(moving.sum()),
                    "unexplained_moving": int((moving & ~explained).sum()),
                })  # fmt: skip
            assert len(frames) <= len(all_frames)
            print(f"{seq} {method}: scored {len(all_frames)} frames")

    recall_rows = []
    for method in METHODS:
        for cls in MAIN_CLASSES:
            for motion in ("all", "moving", "still"):
                for lo, hi in [*BANDS, (1, 28)]:
                    g = [o for o in objects_rows if o["method"] == method and o["class"] == cls
                         and lo <= o["range_m"] < hi
                         and (motion == "all" or o["moving"] == (motion == "moving"))]  # fmt: skip
                    if not g:
                        continue
                    found = sum(o["found"] for o in g)
                    recall_rows.append({
                        "method": method, "class": cls, "motion": motion,
                        "range_band_m": f"{lo} to {hi}", "objects": len(g), "found": found,
                        "recall": round(found / len(g), 3),
                    })  # fmt: skip
    write_csv(out_dir / "recall_by_range.csv", recall_rows)

    seq_rows = []  # per sequence, for confidence intervals over sequences
    for method in METHODS:
        for seq in args.sequences:
            for cls in MAIN_CLASSES:
                for motion in ("moving", "still"):
                    g = [o for o in objects_rows if o["method"] == method and o["sequence"] == seq
                         and o["class"] == cls and o["moving"] == (motion == "moving")]  # fmt: skip
                    if g:
                        seq_rows.append({"method": method, "sequence": seq, "class": cls,
                                         "motion": motion, "objects": len(g),
                                         "found": sum(o["found"] for o in g)})  # fmt: skip
    write_csv(out_dir / "recall_by_sequence.csv", seq_rows)

    summary = []
    for method in METHODS:
        fr = [r for r in frame_rows if r["method"] == method]
        ob = [o for o in objects_rows if o["method"] == method and o["class"] in MAIN_CLASSES]
        times = [np.load(CACHE / f"points_{s}_{method}.npz") for s in args.sequences]
        row = {
            "method": method,
            "frames": len(fr),
            "points_per_frame": round(float(np.mean([r["points"] for r in fr])), 1),
            "moving_points_per_frame": round(float(np.mean([r["moving_points"] for r in fr])), 1),
            "unexplained_moving_per_frame": round(
                float(np.mean([r["unexplained_moving"] for r in fr])), 2
            ),
        }
        for motion in ("moving", "still"):
            g = [o for o in ob if o["moving"] == (motion == "moving")]
            row[f"recall_{motion}"] = round(sum(o["found"] for o in g) / len(g), 3)
            row[f"objects_{motion}"] = len(g)
        row["median_fft_ms"] = median_ms(times, "fft_time_s")
        row["median_detect_ms"] = median_ms(times, "detect_time_s")
        summary.append(row)
        print(row)
    write_csv(out_dir / "summary.csv", summary)

    offsets = []
    for method in METHODS:
        for cls in MAIN_CLASSES:
            mine = [o for o in objects_rows if o["method"] == method and o["class"] == cls]
            g = [o["offset_m"] for o in mine if o["offset_m"] is not None]
            n_all = len(mine)
            e = np.asarray(g)
            offsets.append({
                "method": method, "class": cls, "objects": n_all,
                "with_detection_within_3m_in_angle": len(e),
                "median_signed_offset_m": round(float(np.median(e)), 3),
                "median_abs_offset_m": round(float(np.median(np.abs(e))), 3),
                "share_within_0p5_m": round(float(np.mean(np.abs(e) <= 0.5)), 3),
            })  # fmt: skip
    write_csv(out_dir / "range_offset_by_class.csv", offsets)
    return 0


if __name__ == "__main__":
    sys.exit(main())
