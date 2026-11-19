"""Hero image and social preview from one frame of a test-day sequence.

Runs the frozen pipeline (OS-CFAR points, DBSCAN, Kalman tracker, configs/pipeline.yaml) up to
the chosen frame, then draws: the camera frame; a bird's-eye view with range rings, still and
moving detections, each reported track with its 1.5 s trail, and the labelled boxes in class
colours; and the frame's range-Doppler map. Picks a frame with up to three tracks matching labelled
objects, the nearest such scene, unless --frame is given.

Outputs: assets/hero.png (README) and assets/social-preview.png (1280 x 640, for GitHub).
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict, deque
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Rectangle

from radar_perception.cluster import ClusterConfig, cluster_frame, label_gate_m, summarise_clusters
from radar_perception.cube import (
    ProcessingConfig,
    channel_power,
    range_axis_m,
    speed_axis_m_per_s,
    to_db,
)
from radar_perception.frames import load_frame
from radar_perception.labels import MAIN_CLASSES, group_by_frame, read_sequence_labels
from radar_perception.plotting import (
    INK,
    INK_MUTED,
    INK_SECONDARY,
    MAP_CMAP,
    SURFACE,
    class_style,
    use_style,
)
from radar_perception.pointcloud import range_doppler_cube
from radar_perception.radar_config import RadarConfig
from radar_perception.tracker import Tracker, TrackerConfig

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
CACHE = REPO / "data" / "cache"
TRACK_COLOR = "#eda100"
TRAIL = 45


def run_tracker(seq, cfg, pc, cc, tc):
    pts = dict(np.load(CACHE / f"points_{seq}_os.npz"))
    keys = [k for k, v in pts.items() if v.shape == pts["frame"].shape]
    _, objects = read_sequence_labels(RAW / seq / "text_labels")
    by_frame = group_by_frame([o for o in objects if o.class_name in MAIN_CLASSES])
    tracker = Tracker(tc, 1.0 / cfg.frame_period_s)
    trails = defaultdict(lambda: deque(maxlen=TRAIL))
    frames = {}
    for k in range(int(pts["frame"].min()), int(pts["frame"].max()) + 1):
        sel = pts["frame"] == k
        p = {key: pts[key][sel] for key in keys}
        idx, labels = cluster_frame(p, cc, cfg.max_speed_m_per_s)
        cl = summarise_clusters(p, idx, labels, cfg.max_speed_m_per_s)
        z = np.array([[c["x_m"], c["y_m"], c["speed_m_per_s"]] for c in cl]).reshape(-1, 3)
        reports = tracker.step(k, z)
        for r in reports:
            trails[r["track_id"]].append((r["x_m"], r["y_m"]))
        objs = by_frame.get(k + pc.label_frame_offset, [])
        matched = sum(
            any(np.hypot(r["x_m"] - o.x, r["y_m"] - o.y) <= label_gate_m(o) for r in reports)
            for o in objs
        )
        live = [r["track_id"] for r in reports]
        frames[k] = {"points": p, "reports": reports, "objects": objs, "matched": matched,
                     "trails": {t: list(trails[t]) for t in live}}  # fmt: skip
    return frames


def draw_birdseye(ax, f, cc, max_range=24.0):
    th = np.radians(np.linspace(-70, 70, 141))
    for r in range(5, int(max_range) + 1, 5):
        ax.plot(r * np.sin(th), r * np.cos(th), color="#e1e0d9", lw=0.8, zorder=0)
        ax.text(0.0, r + 0.2, f"{r} m", fontsize=7, color=INK_MUTED, ha="center")
    p = f["points"]
    moving = np.abs(p["speed_m_per_s"]) >= cc.min_speed_m_per_s
    ax.plot(p["x_m"][~moving], p["y_m"][~moving], ".", ms=2.5, color="#c3c2b7", zorder=1)
    ax.plot(p["x_m"][moving], p["y_m"][moving], "o", ms=3, color=INK_MUTED, mec="none", zorder=2)
    for o in f["objects"]:
        st = class_style(o.class_name)
        ax.add_patch(Rectangle((o.x - o.width / 2, o.y - o.length / 2), o.width, o.length,
                               fill=False, ec=st["color"], lw=1.8, zorder=3))  # fmt: skip
    for r in f["reports"]:
        trail = np.array(f["trails"][r["track_id"]])
        if len(trail) > 1:
            ax.plot(trail[:, 0], trail[:, 1], color=TRACK_COLOR, lw=1.6, zorder=4)
        ax.plot(r["x_m"], r["y_m"], "o", ms=6, color=TRACK_COLOR, mec=INK, mew=0.8, zorder=5)
        ax.annotate(f"{abs(r['radial_speed_m_per_s']):.1f} m/s", (r["x_m"], r["y_m"]),
                    xytext=(6, 4), textcoords="offset points", fontsize=7, color=INK_SECONDARY,
                    bbox={"boxstyle": "round,pad=0.12", "fc": SURFACE, "ec": "none", "alpha": 0.85},
                    zorder=6)  # fmt: skip
    ax.set_aspect("equal")
    ax.set_xlim(-14, 14)
    ax.set_ylim(0, max_range + 1)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m), forward")
    ax.grid(False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequence", default="2019_05_29_mlms006")
    ap.add_argument("--frame", type=int, default=None)
    args = ap.parse_args(argv)
    cfg = RadarConfig.from_yaml(REPO / "configs" / "radar.yaml")
    pc = ProcessingConfig.from_yaml(REPO / "configs" / "pipeline.yaml")
    with open(REPO / "configs" / "pipeline.yaml", encoding="utf-8") as f:
        conf = yaml.safe_load(f)
    cc = ClusterConfig.from_dict(conf["clustering"])
    tc = TrackerConfig.from_dict({**conf["tracker"], "max_speed_m_per_s": cfg.max_speed_m_per_s})
    frames = run_tracker(args.sequence, cfg, pc, cc, tc)

    def score(j):  # at least two matched objects, then as near as possible
        objs = frames[j]["objects"]
        near = -np.mean([np.hypot(o.x, o.y) for o in objs]) if objs else -99.0
        return (min(frames[j]["matched"], 3), near)

    k = args.frame or max(frames, key=score)
    f = frames[k]
    image = mpimg.imread(RAW / args.sequence / "images_0" / f"{k + pc.label_frame_offset:010d}.jpg")
    _, adc = load_frame(RAW / args.sequence / "radar_raw_frame" / f"{k:06d}.mat")
    db = to_db(channel_power(range_doppler_cube(adc, pc)))
    r_axis, v_axis = range_axis_m(cfg, pc), speed_axis_m_per_s(cfg, pc)
    view = r_axis >= pc.min_range_m

    use_style()
    fig = plt.figure(figsize=(11.0, 3.9), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 0.75])
    ax = fig.add_subplot(gs[0])
    ax.imshow(image, origin="upper")
    ax.set_axis_off()
    ax.set_title("Camera (for reference only)")
    ax = fig.add_subplot(gs[1])
    draw_birdseye(ax, f, cc)
    ax.set_title("Radar: tracks (orange) and labelled boxes")
    ax = fig.add_subplot(gs[2])
    ax.imshow(db, aspect="auto", cmap=MAP_CMAP, vmin=np.median(db[view]) + 3,
              vmax=np.percentile(db[view], 99.95),
              extent=[v_axis[0], v_axis[-1], r_axis[0], r_axis[-1]])  # fmt: skip
    ax.set_ylim(0, 25)
    ax.set_xlabel("Radial speed (m/s)")
    ax.set_ylabel("Range (m)")
    ax.set_title("Range-Doppler map")
    ax.grid(False)
    out = REPO / "assets" / "hero.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"{args.sequence} frame {k}: {len(f['reports'])} tracks, {f['matched']} labelled objects "
          f"matched; wrote {out.relative_to(REPO)}")  # fmt: skip

    # Social preview: 1280 x 640 px at 150 dpi.
    fig = plt.figure(figsize=(1280 / 150, 640 / 150), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    tx = fig.add_axes([0.04, 0.08, 0.50, 0.84])
    tx.set_axis_off()
    tx.text(0.0, 0.80, "Pedestrians, cyclists and cars\nfrom one radar chip", fontsize=19,
            fontweight="bold", color=INK, va="top")  # fmt: skip
    tx.text(0.0, 0.40, "Raw 77 GHz samples from a TI AWR1843 board\nturned into tracked, "
            "classified road users,\nscored on a recording day it never saw.",
            fontsize=10.5, color=INK_SECONDARY, va="top")  # fmt: skip
    tx.text(0.0, 0.02, "Python  ·  Kalman tracking  ·  CFAR  ·  MIMO angle  ·  micro-Doppler",
            fontsize=8.5, color=INK_MUTED)  # fmt: skip
    ax = fig.add_axes([0.58, 0.10, 0.40, 0.84])
    draw_birdseye(ax, f, cc)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(labelsize=7)
    with plt.rc_context({"savefig.bbox": "standard"}):  # exact 1280 x 640, no cropping
        fig.savefig(REPO / "assets" / "social-preview.png", dpi=150)
    plt.close(fig)
    print("wrote assets/social-preview.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
