"""Detection figures.

1. reports/figures/detection_recall_vs_range.png: share of labelled objects found, by range,
   for CA-CFAR (baseline) and OS-CFAR, one panel per class (from
   reports/detection/<tag>/recall_by_range.csv; bands with fewer than 20 objects are left out).
2. reports/figures/cfar_frame_<sequence>_<frame>.png: one range-Doppler map with the cells each
   detector reports, and the labelled objects (range and labelled range rate).
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

from radar_perception.cfar import CfarConfig, detect
from radar_perception.cube import (
    ProcessingConfig,
    channel_power,
    range_axis_m,
    speed_axis_m_per_s,
    to_db,
)
from radar_perception.frames import load_frame
from radar_perception.labels import (
    MAIN_CLASSES,
    group_by_frame,
    label_range_m,
    range_rates,
    read_sequence_labels,
)
from radar_perception.plotting import INK_SECONDARY, MAP_CMAP, SURFACE, class_style, use_style
from radar_perception.pointcloud import range_doppler_cube
from radar_perception.radar_config import RadarConfig

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
FIGS = REPO / "reports" / "figures"
METHOD_STYLE = {
    "ca": {"color": "#6250d6", "marker": "o", "label": "CA-CFAR (baseline)"},
    "os": {"color": "#eda100", "marker": "s", "label": "OS-CFAR"},
}
MIN_OBJECTS = 20
MAX_RANGE_M = 28.0


def plot_recall(tag: str) -> None:
    rows = list(
        csv.DictReader(
            open(REPO / "reports/detection" / tag / "recall_by_range.csv", encoding="utf-8")
        )
    )
    shown = [float(r["recall"]) for r in rows if r["motion"] == "all"
             and r["range_band_m"] != "1 to 28" and int(r["objects"]) >= MIN_OBJECTS]  # fmt: skip
    y_floor = np.floor((min(shown) - 0.02) * 20) / 20  # round down to 0.05
    use_style()
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.2), sharey=True, layout="constrained")
    for ax, cls in zip(axes, MAIN_CLASSES, strict=True):
        for method, st in METHOD_STYLE.items():
            g = [r for r in rows if r["method"] == method and r["class"] == cls
                 and r["motion"] == "all" and r["range_band_m"] != "1 to 28"
                 and int(r["objects"]) >= MIN_OBJECTS]  # fmt: skip
            x = [np.mean([float(v) for v in r["range_band_m"].split(" to ")]) for r in g]
            y = [float(r["recall"]) for r in g]
            ax.plot(x, y, color=st["color"], marker=st["marker"], ms=6, mec=SURFACE, mew=1.0,
                    lw=2.0, label=st["label"])  # fmt: skip
        n = sum(int(r["objects"]) for r in rows if r["method"] == "os" and r["class"] == cls
                and r["motion"] == "all" and r["range_band_m"] == "1 to 28")  # fmt: skip
        ax.set_title(f"{cls.capitalize()} ({n} labelled)")
        ax.set_xlabel("Range (m)")
        ax.set_xlim(0, 28)
        ax.set_ylim(y_floor, 1.005)  # zoomed to the data; the label says where the axis starts
    axes[0].set_ylabel(f"Share of labelled objects found (axis from {y_floor:.2f})")
    axes[0].legend(loc="lower left")
    FIGS.mkdir(parents=True, exist_ok=True)
    out = FIGS / "detection_recall_vs_range.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out.relative_to(REPO)}")


def plot_frame(seq: str, label_frame: int) -> None:
    cfg = RadarConfig.from_yaml(REPO / "configs" / "radar.yaml")
    pc = ProcessingConfig.from_yaml(REPO / "configs" / "pipeline.yaml")
    with open(REPO / "configs" / "pipeline.yaml", encoding="utf-8") as f:
        base = CfarConfig.from_dict(yaml.safe_load(f)["cfar"])
    radar_frame = label_frame - pc.label_frame_offset
    _, adc = load_frame(RAW / seq / "radar_raw_frame" / f"{radar_frame:06d}.mat")
    power = channel_power(range_doppler_cube(adc, pc))
    r_axis, v_axis = range_axis_m(cfg, pc), speed_axis_m_per_s(cfg, pc)
    _, objects = read_sequence_labels(RAW / seq / "text_labels")
    objs = group_by_frame(objects).get(label_frame, [])
    rates = range_rates(objects, 1.0 / cfg.frame_period_s)
    db = to_db(power)
    in_view = (r_axis >= pc.min_range_m) & (r_axis <= MAX_RANGE_M)
    floor, top = np.median(db[in_view]) + 3.0, np.percentile(db[in_view], 99.95)
    dv, dr = v_axis[1] - v_axis[0], r_axis[1] - r_axis[0]
    extent = [v_axis[0] - dv / 2, v_axis[-1] + dv / 2, r_axis[0] - dr / 2, r_axis[-1] + dr / 2]

    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0), sharey=True, layout="constrained")
    for ax, (method, st) in zip(axes, METHOD_STYLE.items(), strict=True):
        hits, _ = detect(power, replace(base, method=method))
        hits[~in_view, :] = False
        ax.imshow(db, aspect="auto", cmap=MAP_CMAP, vmin=floor, vmax=top, extent=extent)
        i, j = np.nonzero(hits)
        ax.plot(v_axis[j], r_axis[i], st["marker"], ms=4, mfc="none", mec=st["color"], mew=1.0)
        for o in objs:
            rate = rates.get((o.uid, o.frame))
            if rate is None:
                continue
            cs = class_style(o.class_name)
            ax.plot(rate, label_range_m(o), cs["marker"], color=cs["color"], ms=9, mfc="none",
                    mew=1.6)  # fmt: skip
            ax.annotate(o.class_name, (rate, label_range_m(o)), xytext=(8, 6),
                        textcoords="offset points", fontsize=7.5, color=INK_SECONDARY,
                        bbox={"boxstyle": "round,pad=0.15", "fc": SURFACE, "ec": "none",
                              "alpha": 0.9})  # fmt: skip
        ax.set_title(f"{st['label']}: {int(hits.sum())} detections")
        ax.set_xlabel("Radial speed (m/s), positive = moving away")
        ax.set_ylim(0, MAX_RANGE_M)
        ax.grid(False)
    axes[0].set_ylabel("Range (m)")
    out = FIGS / f"cfar_frame_{seq}_{label_frame}.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out.relative_to(REPO)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequence", default="2019_04_30_mlms000")
    ap.add_argument("--label-frame", type=int, default=89)
    ap.add_argument("--tag", default="dev_2seq")
    args = ap.parse_args(argv)
    plot_recall(args.tag)
    plot_frame(args.sequence, args.label_frame)
    return 0


if __name__ == "__main__":
    sys.exit(main())
