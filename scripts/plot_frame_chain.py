"""One frame through the first half of the chain: camera, raw chirp, range profile, range-Doppler.

Picks a frame with a labelled pedestrian, cyclist and car that are well apart in range (or the
frame given with --label-frame), processes the matching radar frame, and overlays the labelled
range and range rate of each object on the range-Doppler map.

Output: reports/figures/frame_chain_<sequence>_<label frame>.png
"""

from __future__ import annotations

import argparse
import itertools
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

from radar_perception.cube import (
    ProcessingConfig,
    channel_power,
    doppler_fft,
    moving_range_power,
    range_axis_m,
    range_fft,
    speed_axis_m_per_s,
    to_db,
)
from radar_perception.frames import load_frame
from radar_perception.labels import MAIN_CLASSES, read_sequence_labels
from radar_perception.plotting import (
    INK,
    INK_MUTED,
    INK_SECONDARY,
    MAP_CMAP,
    SURFACE,
    class_style,
    use_style,
)
from radar_perception.radar_config import RadarConfig

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
FIGS = REPO / "reports" / "figures"
MAX_RANGE_M = 28.0
RATE_HALF_WINDOW = 3


def labelled_objects(seq: str, fps: float):
    _, objects = read_sequence_labels(RAW / seq / "text_labels")
    by_frame = defaultdict(list)
    rng = {}
    for o in objects:
        by_frame[o.frame].append(o)
        rng[(o.uid, o.frame)] = float(np.hypot(o.x, o.y))

    def range_rate(o):
        """Labelled range rate: centred difference over +-3 frames, else one-sided."""
        h = RATE_HALF_WINDOW
        for lo, hi in ((-h, h), (0, h), (-h, 0), (-1, 1)):
            a, b = (o.uid, o.frame + lo), (o.uid, o.frame + hi)
            if a in rng and b in rng:
                return (rng[b] - rng[a]) * fps / (hi - lo)
        return None

    return by_frame, range_rate


def pick_frame(seq: str, by_frame: dict, offset: int) -> int:
    best, best_gap = None, -1.0
    for f in sorted(by_frame):
        objs = by_frame[f]
        if not set(MAIN_CLASSES) <= {o.class_name for o in objs}:
            continue
        if not (RAW / seq / "radar_raw_frame" / f"{f - offset:06d}.mat").exists():
            continue
        ranges = [np.hypot(o.x, o.y) for o in objs]
        gap = min(abs(a - b) for a, b in itertools.combinations(ranges, 2))
        if gap > best_gap:
            best, best_gap = f, gap
    if best is None:
        raise SystemExit(f"{seq}: no frame with a pedestrian, a cyclist and a car")
    return best


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequence", default="2019_04_30_mlms000")
    ap.add_argument("--label-frame", type=int, default=None)
    args = ap.parse_args(argv)

    cfg = RadarConfig.from_yaml(REPO / "configs" / "radar.yaml")
    pc = ProcessingConfig.from_yaml(REPO / "configs" / "pipeline.yaml")
    fps = 1.0 / cfg.frame_period_s
    offset = pc.label_frame_offset  # radar frame k matches label frame k + offset
    by_frame, range_rate = labelled_objects(args.sequence, fps)
    f_label = args.label_frame or pick_frame(args.sequence, by_frame, offset)
    f_radar = f_label - offset
    _, adc = load_frame(RAW / args.sequence / "radar_raw_frame" / f"{f_radar:06d}.mat")
    image = mpimg.imread(RAW / args.sequence / "images_0" / f"{f_label:010d}.jpg")

    rc = range_fft(adc, pc)
    r_axis = range_axis_m(cfg, pc)
    v_axis = speed_axis_m_per_s(cfg, pc)
    all_db = to_db(channel_power(rc).mean(axis=1))
    moving_db = to_db(moving_range_power(rc) / adc.shape[1])
    rd_db = to_db(channel_power(doppler_fft(rc, pc)))
    in_view = (r_axis >= pc.min_range_m) & (r_axis <= MAX_RANGE_M)

    use_style()
    fig = plt.figure(figsize=(7.6, 6.4), layout="constrained")
    gs = fig.add_gridspec(2, 2)

    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(image, origin="upper")
    ax.set_axis_off()
    ax.set_title(f"(a) Camera, frame {f_label}")

    ax = fig.add_subplot(gs[0, 1])
    t_us = np.arange(cfg.adc_samples) / cfg.sample_rate_hz * 1e6
    chirp = adc[:, 0, 0, 0]
    ax.plot(t_us, chirp.real, color=INK, lw=1.0, label="I")
    ax.plot(t_us, chirp.imag, color=INK_MUTED, lw=1.0, label="Q")
    ax.set_xlabel("Time within the chirp (µs)")
    ax.set_ylabel("ADC value")
    ax.set_title("(b) Raw samples of one chirp (RX1, TX1)")
    ax.legend(loc="upper right", ncols=2)

    ax = fig.add_subplot(gs[1, 0])
    ax.plot(r_axis[in_view], all_db[in_view], color=INK, lw=1.2, label="all returns")
    ax.plot(r_axis[in_view], moving_db[in_view], color=INK_MUTED, lw=1.2, label="moving only")
    y_mark = all_db[in_view].max() + 4
    for o in by_frame[f_label]:
        st = class_style(o.class_name)
        ax.plot(
            np.hypot(o.x, o.y), y_mark, st["marker"], color=st["color"], ms=6, mec=SURFACE, mew=1.0
        )
    ax.set_xlim(0, MAX_RANGE_M)
    ax.set_xlabel("Range (m)")
    ax.set_ylabel("Power (dB, relative)")
    ax.set_title("(c) Range profile, markers at labelled ranges")
    ax.legend(loc="lower left")

    ax = fig.add_subplot(gs[1, 1])
    floor = np.median(rd_db[in_view]) + 3.0
    top = np.percentile(rd_db[in_view], 99.95)
    dv = v_axis[1] - v_axis[0]
    dr = r_axis[1] - r_axis[0]
    im = ax.imshow(
        rd_db,
        aspect="auto",
        cmap=MAP_CMAP,
        vmin=floor,
        vmax=top,
        extent=[v_axis[0] - dv / 2, v_axis[-1] + dv / 2, r_axis[0] - dr / 2, r_axis[-1] + dr / 2],
    )
    for o in by_frame[f_label]:
        rate = range_rate(o)
        if rate is None:
            continue
        st = class_style(o.class_name)
        r = np.hypot(o.x, o.y)
        ax.plot(rate, r, st["marker"], color=st["color"], ms=7, mfc="none", mew=1.4)
        ax.annotate(
            o.class_name,
            (rate, r),
            xytext=(-8, 6) if rate > 0 else (8, 6),  # label on the side away from the edge
            ha="right" if rate > 0 else "left",
            textcoords="offset points",
            fontsize=7.5,
            color=INK_SECONDARY,
            bbox={"boxstyle": "round,pad=0.15", "fc": SURFACE, "ec": "none", "alpha": 0.9},
        )
    ax.set_ylim(0, MAX_RANGE_M)
    ax.set_xlabel("Radial speed (m/s), positive = moving away")
    ax.set_ylabel("Range (m)")
    ax.set_title(f"(d) Range-Doppler map, radar frame {f_radar}")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.set_label("Power (dB, relative)", color=INK_SECONDARY)
    cb.outline.set_visible(False)

    FIGS.mkdir(parents=True, exist_ok=True)
    out = FIGS / f"frame_chain_{args.sequence}_{f_label}.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"label frame {f_label}, radar frame {f_radar}: wrote {out.relative_to(REPO)}")
    for o in by_frame[f_label]:
        rate = range_rate(o)
        print(
            f"  {o.class_name:10s} uid {o.uid:3d} range {np.hypot(o.x, o.y):5.2f} m, "
            f"labelled range rate {'n/a' if rate is None else f'{rate:+.2f} m/s'}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
