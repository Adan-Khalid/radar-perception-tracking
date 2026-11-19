"""Moving demo of the tracker on a held-out test-day recording.

Runs the frozen pipeline (OS-CFAR points, DBSCAN, Kalman tracker; configs/pipeline.yaml) over
2019_05_29_pbms007 and draws 10 s of it (radar frames 336 to 635) in real time: the camera frame,
the bird's-eye view with each reported track, its 1.5 s trail and the labelled boxes, and the
frame's range-Doppler map. A labelled ID repeated within one frame keeps its first row, as in
scoring (DECISIONS D14).

Outputs (frames are rendered to data/cache/demo_frames/, then encoded with ffmpeg):
- assets/demo.gif: 10 frames per second (every third radar frame), for the README;
- data/cache/demo.mp4: the same frames as H.264 video.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import yaml
from make_hero import CACHE, RAW, REPO, TRACK_COLOR, draw_birdseye, run_tracker
from matplotlib.lines import Line2D

from radar_perception.cluster import ClusterConfig
from radar_perception.cube import (
    ProcessingConfig,
    channel_power,
    range_axis_m,
    speed_axis_m_per_s,
    to_db,
)
from radar_perception.frames import load_frame
from radar_perception.plotting import INK, INK_SECONDARY, MAP_CMAP, class_style, use_style
from radar_perception.pointcloud import range_doppler_cube
from radar_perception.radar_config import RadarConfig
from radar_perception.tracker import TrackerConfig

STEP = 3  # every third radar frame: 30 / 3 = 10 frames per second, real time
FPS = 10


def first_row_per_id(objects: list) -> list:
    seen, keep = set(), []
    for o in objects:
        if o.uid not in seen:
            seen.add(o.uid)
            keep.append(o)
    return keep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequence", default="2019_05_29_pbms007")
    ap.add_argument("--start", type=int, default=336)
    ap.add_argument("--seconds", type=float, default=10.0)
    args = ap.parse_args(argv)
    if shutil.which("ffmpeg") is None:
        print("ffmpeg not found on PATH")
        return 1
    cfg = RadarConfig.from_yaml(REPO / "configs" / "radar.yaml")
    pc = ProcessingConfig.from_yaml(REPO / "configs" / "pipeline.yaml")
    with open(REPO / "configs" / "pipeline.yaml", encoding="utf-8") as f:
        conf = yaml.safe_load(f)
    cc = ClusterConfig.from_dict(conf["clustering"])
    tc = TrackerConfig.from_dict({**conf["tracker"], "max_speed_m_per_s": cfg.max_speed_m_per_s})
    frames = run_tracker(args.sequence, cfg, pc, cc, tc)
    r_axis, v_axis = range_axis_m(cfg, pc), speed_axis_m_per_s(cfg, pc)
    view = r_axis >= pc.min_range_m
    fps_radar = 1.0 / cfg.frame_period_s
    stop = args.start + int(round(args.seconds * fps_radar))

    out_dir = CACHE / "demo_frames"
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    use_style()
    handles = [
        Line2D([], [], color=TRACK_COLOR, marker="o", mec=INK, lw=1.6, label="radar track"),
        Line2D([], [], color=class_style("pedestrian")["color"], marker="s", mfc="none", lw=0,
               ms=8, label="labelled pedestrian"),
        Line2D([], [], color=class_style("cyclist")["color"], marker="s", mfc="none", lw=0,
               ms=8, label="labelled cyclist"),
    ]  # fmt: skip
    for n, k in enumerate(range(args.start, stop, STEP)):
        f = dict(frames[k])
        f["objects"] = first_row_per_id(f["objects"])
        image = mpimg.imread(
            RAW / args.sequence / "images_0" / f"{k + pc.label_frame_offset:010d}.jpg"
        )[::2, ::2]
        _, adc = load_frame(RAW / args.sequence / "radar_raw_frame" / f"{k:06d}.mat")
        db = to_db(channel_power(range_doppler_cube(adc, pc)))

        fig = plt.figure(figsize=(10.8, 4.6), dpi=100)
        gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1.15, 0.7], left=0.02, right=0.98,
                              bottom=0.12, top=0.84, wspace=0.18)  # fmt: skip
        fig.text(0.02, 0.95, "Radar only, on a recording day held out from tuning",
                 fontsize=12, fontweight="bold", color=INK)  # fmt: skip
        fig.text(0.98, 0.95, f"t = {(k - args.start) / fps_radar:4.1f} s", fontsize=11,
                 color=INK_SECONDARY, ha="right")  # fmt: skip
        ax = fig.add_subplot(gs[0])
        ax.imshow(image, origin="upper")
        ax.set_axis_off()
        ax.set_title("Camera (for reference only)")
        ax = fig.add_subplot(gs[1])
        draw_birdseye(ax, f, cc)
        for t in ax.texts:  # keep ring labels outside the zoomed view off the figure
            t.set_clip_on(True)
        ax.set_xlim(-6, 8)
        ax.set_ylim(3, 15)
        ax.set_xlabel("x (m), sideways")
        ax.set_ylabel("y (m), ahead")
        ax.set_title("Bird's-eye view: tracks and labelled boxes")
        ax.legend(handles=handles, loc="lower left", fontsize=8)
        ax = fig.add_subplot(gs[2])
        ax.imshow(db, aspect="auto", cmap=MAP_CMAP, vmin=np.median(db[view]) + 3,
                  vmax=np.percentile(db[view], 99.95), origin="lower",
                  extent=[v_axis[0], v_axis[-1], r_axis[0], r_axis[-1]])  # fmt: skip
        ax.set_ylim(0, 20)
        ax.set_xlabel("Radial speed (m/s)")
        ax.set_ylabel("Range (m)")
        ax.set_title("Range-Doppler map")
        ax.grid(False)
        with plt.rc_context({"savefig.bbox": "standard"}):  # every frame exactly the same size
            fig.savefig(out_dir / f"frame_{n:03d}.png", dpi=100)
        plt.close(fig)
    print(f"rendered {n + 1} frames ({args.sequence} {args.start} to {stop - 1})")

    gif = REPO / "assets" / "demo.gif"
    mp4 = REPO / "data" / "cache" / "demo.mp4"
    mp4.parent.mkdir(exist_ok=True)
    pattern = str(out_dir / "frame_%03d.png")
    palette = ("split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];"
               "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")  # fmt: skip
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", pattern,
                    "-vf", palette, str(gif)], check=True)  # fmt: skip
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", pattern,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-r", "30",
                    "-movflags", "+faststart", str(mp4)], check=True)  # fmt: skip
    for p in (gif, mp4):
        print(f"wrote {p.relative_to(REPO)} ({p.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
