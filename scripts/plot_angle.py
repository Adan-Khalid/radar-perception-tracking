"""Angle figures: the TX2 motion-phase test, and a bird's-eye view of one frame.

1. reports/figures/angle_error_vs_speed.png (data in reports/checks/angle_vs_speed.csv):
   median angle error against the measured radial speed, with no correction and with the
   textbook TX2 correction, next to what each would look like on synthetic frames:
   (a) frames that contain the TX2 motion phase, left uncorrected;
   (b) frames whose motion phase was already removed, corrected again.
   Needs data/cache/angle_objects.csv from scripts/check_angle.py.
2. reports/figures/birdseye_<sequence>_<frame>.png: camera next to a bird's-eye map of the
   moving objects (range-azimuth power summed over Doppler bins faster than 0.3 m/s), with the
   labelled positions on top.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

from radar_perception.cube import (
    ProcessingConfig,
    channel_power,
    doppler_fft,
    range_axis_m,
    range_fft,
    speed_axis_m_per_s,
    to_db,
)
from radar_perception.frames import load_frame
from radar_perception.labels import group_by_frame, read_sequence_labels
from radar_perception.mimo import (
    angle_axis_deg,
    angle_spectrum,
    compensate_tdm,
    doppler_bin_hz,
    estimate_angle,
    virtual_array,
)
from radar_perception.plotting import (
    INK_MUTED,
    INK_SECONDARY,
    MAP_CMAP,
    SURFACE,
    class_style,
    use_style,
)
from radar_perception.radar_config import RadarConfig
from radar_perception.simulate import Target, simulate_frame

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
CACHE = REPO / "data" / "cache"
FIGS = REPO / "reports" / "figures"
CHECKS = REPO / "reports" / "checks"
NONE_COLOR, CORR_COLOR = "#6250d6", "#eda100"
BINS = np.arange(-8.0, 8.5, 1.0)
MIN_PER_BIN = 10  # bins written to the CSV
PLOT_MIN = 30  # bins drawn in the figure
MAX_RANGE_M = 28.0
MAX_AZ_DEG = 70.0


def measured_bins(cfg) -> list[dict]:
    rows = list(csv.DictReader(open(CACHE / "angle_objects.csv", encoding="utf-8")))
    out = []
    for mode, label in (("none", "no correction"), ("no_wrap", "textbook TX2 correction")):
        g = [r for r in rows if r["order"] == "tx0_first" and r["delayed_tx"] == "1"
             and r["mode"] == mode]  # fmt: skip
        v = np.array([float(r["cell_speed_m_per_s"]) for r in g])
        e = np.array([float(r["angle_deg"]) - float(r["label_azimuth_deg"]) for r in g])
        for lo, hi in zip(BINS[:-1], BINS[1:], strict=True):
            m = (v >= lo) & (v < hi)
            if m.sum() >= MIN_PER_BIN:
                out.append({"correction": label, "speed_bin_low": lo, "speed_bin_high": hi,
                            "objects": int(m.sum()),
                            "median_error_deg": round(float(np.median(e[m])), 2)})  # fmt: skip
    CHECKS.mkdir(parents=True, exist_ok=True)
    with open(CHECKS / "angle_vs_speed.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    return out


def predicted(cfg, pc, speeds):
    """Angle error on synthetic frames at boresight, for the two situations in the figure."""
    present, absent = [], []
    f_axis = doppler_bin_hz(pc.doppler_n_fft, cfg.loop_time_s)
    for v in speeds:
        rd = doppler_fft(range_fft(simulate_frame(cfg, [Target(10.0, v, 0.0)]), pc), pc)
        i, j = np.unravel_index(np.argmax(channel_power(rd)), rd.shape[:2])
        kw = {
            "chirp_duration_s": cfg.chirp_duration_s,
            "spacing_wavelengths": cfg.element_spacing_wavelengths,
            "n_fft": pc.angle_n_fft,
        }
        present.append(estimate_angle(rd[i, j], f_axis[j], mode="none", **kw)["angle_deg"])
        pre = compensate_tdm(rd[i, j], f_axis[j], cfg.chirp_duration_s)
        absent.append(estimate_angle(pre, f_axis[j], mode="no_wrap", **kw)["angle_deg"])
    return np.array(present), np.array(absent)


def plot_vs_speed(cfg, pc) -> None:
    rows = measured_bins(cfg)
    speeds = np.linspace(-7.5, 7.5, 61)
    present, absent = predicted(cfg, pc, speeds)
    use_style()
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    ax.plot(speeds, present, color=NONE_COLOR, lw=1.0, ls=":")
    ax.plot(speeds, absent, color=CORR_COLOR, lw=1.0, ls=":")
    for label, color, marker, text_xy in (
        ("no correction", NONE_COLOR, "o", (-7.6, -2.6)),
        ("textbook TX2 correction", CORR_COLOR, "s", (-4.0, 5.6)),
    ):
        g = [r for r in rows if r["correction"] == label and r["objects"] >= PLOT_MIN]
        x = [(r["speed_bin_low"] + r["speed_bin_high"]) / 2 for r in g]
        y = [r["median_error_deg"] for r in g]
        ax.plot(x, y, color=color, marker=marker, ms=6, mec=SURFACE, mew=1.0, lw=2.0)
        ax.text(*text_xy, f"measured, {label}", fontsize=8, color=INK_SECONDARY)
    ax.text(2.4, 5.0, "synthetic: motion phase\npresent, not corrected", ha="left",
            fontsize=7.5, color=INK_MUTED)  # fmt: skip
    ax.text(7.6, -4.6, "synthetic: motion phase already\nremoved, then corrected again",
            ha="right", va="top", fontsize=7.5, color=INK_MUTED)  # fmt: skip
    ax.axhline(0, color="#c3c2b7", lw=0.8)
    ax.set_ylim(-7, 7)
    ax.set_xlim(-8.2, 8.2)
    ax.set_xlabel("Measured radial speed (m/s), positive = moving away")
    ax.set_ylabel("Median angle error (deg)")
    ax.set_title("Does the recording still contain the TX2 motion phase?")
    FIGS.mkdir(parents=True, exist_ok=True)
    out = FIGS / "angle_error_vs_speed.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out.relative_to(REPO)} and reports/checks/angle_vs_speed.csv")


def plot_birdseye(cfg, pc, seq: str, label_frame: int) -> None:
    radar_frame = label_frame - pc.label_frame_offset
    _, adc = load_frame(RAW / seq / "radar_raw_frame" / f"{radar_frame:06d}.mat")
    image = mpimg.imread(RAW / seq / "images_0" / f"{label_frame:010d}.jpg")
    _, objects = read_sequence_labels(RAW / seq / "text_labels")
    objs = group_by_frame(objects).get(label_frame, [])

    rd = doppler_fft(range_fft(adc, pc), pc)  # (range, doppler, rx, tx)
    moving = np.abs(speed_axis_m_per_s(cfg, pc)) >= pc.min_speed_m_per_s
    cells = rd[:, moving]
    if pc.tdm_correction:  # off for this recording (docs/DECISIONS.md D9)
        f_bins = doppler_bin_hz(pc.doppler_n_fft, cfg.loop_time_s)[moving]
        cells = compensate_tdm(cells, f_bins[None, :], cfg.chirp_duration_s, pc.delayed_tx)
    virt = virtual_array(cells, pc.virtual_order)
    ra = angle_spectrum(virt, pc.angle_n_fft).sum(axis=1)  # (range, angle)
    az = angle_axis_deg(pc.angle_n_fft, cfg.element_spacing_wavelengths, pc.angle_sign)
    r = range_axis_m(cfg, pc)
    keep_r = (r >= pc.min_range_m) & (r <= MAX_RANGE_M)
    keep_a = np.abs(az) <= MAX_AZ_DEG
    db = to_db(ra[np.ix_(keep_r, keep_a)])
    rr, aa = np.meshgrid(r[keep_r], np.radians(az[keep_a]), indexing="ij")

    use_style()
    fig = plt.figure(figsize=(9.0, 3.9), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0])
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(image, origin="upper")
    ax.set_axis_off()
    ax.set_title(f"(a) Camera, frame {label_frame}")

    ax = fig.add_subplot(gs[0, 1])
    floor = np.median(db) + 3.0
    mesh = ax.pcolormesh(rr * np.sin(aa), rr * np.cos(aa), db, cmap=MAP_CMAP, vmin=floor,
                         vmax=np.percentile(db, 99.9), shading="auto", rasterized=True)  # fmt: skip
    for o in objs:
        st = class_style(o.class_name)
        ax.plot(o.x, o.y, st["marker"], color=st["color"], ms=9, mfc="none", mew=1.6)
        ax.annotate(o.class_name, (o.x, o.y), xytext=(8, -3), textcoords="offset points",
                    fontsize=7.5, color=INK_SECONDARY,
                    bbox={"boxstyle": "round,pad=0.15", "fc": SURFACE, "ec": "none",
                          "alpha": 0.9})  # fmt: skip
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xlim(-14, 14)
    ax.set_ylim(0, 24)
    ax.set_xlabel("x (m), lateral")
    ax.set_ylabel("y (m), forward")
    ax.set_title(f"(b) Moving objects seen by the radar, frame {radar_frame}")
    cb = fig.colorbar(mesh, ax=ax, pad=0.01, shrink=0.9)
    cb.set_label("Power (dB, relative)", color=INK_SECONDARY)
    cb.outline.set_visible(False)
    out = FIGS / f"birdseye_{seq}_{label_frame}.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out.relative_to(REPO)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequence", default="2019_04_30_mlms000")
    ap.add_argument("--label-frame", type=int, default=89)
    args = ap.parse_args(argv)
    cfg = RadarConfig.from_yaml(REPO / "configs" / "radar.yaml")
    pc = ProcessingConfig.from_yaml(REPO / "configs" / "pipeline.yaml")
    plot_vs_speed(cfg, pc)
    plot_birdseye(cfg, pc, args.sequence, args.label_frame)
    return 0


if __name__ == "__main__":
    sys.exit(main())
