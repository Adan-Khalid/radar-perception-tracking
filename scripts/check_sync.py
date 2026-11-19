"""Check range direction, speed sign and frame alignment of radar and labels on real data.

For every radar frame of a sequence: range FFT, remove the still part, and take the range of
the strongest moving return and its speed (Doppler FFT at that range). On frames with exactly
one labelled object, compare with the labelled range sqrt(x^2 + y^2) for frame offsets -15..15
and for both range directions (normal and mirrored bins). The best pair gives the alignment;
the correlation of radar speed with the labelled range rate gives the speed sign.

Outputs (per sequence):
- reports/checks/sync_<seq>.csv: every offset and direction tried, with the range errors
- reports/checks/sync_summary.csv: one row per sequence with the chosen values
- reports/figures/range_time_<seq>.png: moving energy against range and time, labels on top
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radar_perception.cube import (
    ProcessingConfig,
    doppler_fft,
    moving_range_power,
    range_axis_m,
    range_fft,
    speed_axis_m_per_s,
    to_db,
)
from radar_perception.frames import frame_index, load_frame
from radar_perception.labels import read_sequence_labels
from radar_perception.plotting import INK_SECONDARY, MAP_CMAP, class_style, use_style
from radar_perception.radar_config import RadarConfig

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
CACHE = REPO / "data" / "cache"
CHECKS = REPO / "reports" / "checks"
FIGS = REPO / "reports" / "figures"
MAX_RANGE_M = 28.0
LAGS = range(-15, 16)
RATE_HALF_WINDOW = 3  # frames each side for the labelled range rate


def mirror(p: np.ndarray) -> np.ndarray:
    return np.roll(p[::-1], 1, axis=0)


def radar_track(seq: str, cfg: RadarConfig, pc: ProcessingConfig) -> dict:
    cache = CACHE / f"range_time_{seq}.npz"
    if cache.exists():
        return dict(np.load(cache))
    files = sorted((RAW / seq / "radar_raw_frame").glob("*.mat"), key=frame_index)
    r_axis = range_axis_m(cfg, pc)
    v_axis = speed_axis_m_per_s(cfg, pc)
    valid = (r_axis >= pc.min_range_m) & (r_axis <= MAX_RANGE_M)
    out = defaultdict(list)
    for n, path in enumerate(files):
        _, adc = load_frame(path)
        rc = range_fft(adc, pc)
        p = moving_range_power(rc)
        for tag, prof in (("normal", p), ("mirrored", mirror(p))):
            b = int(np.argmax(np.where(valid, prof, -np.inf)))
            src_bin = b if tag == "normal" else (-b) % pc.range_n_fft
            cell = rc[src_bin] - rc[src_bin].mean(axis=0, keepdims=True)  # (loops, rx, tx)
            spec = np.abs(doppler_fft(cell[None], pc)[0]) ** 2
            out[f"r_{tag}"].append(r_axis[b])
            out[f"v_{tag}"].append(v_axis[int(np.argmax(spec.sum(axis=(1, 2))))])
        out["frame"].append(frame_index(path))
        out["power_db"].append(to_db(p))
        if n % 150 == 0:
            print(f"  {seq}: frame {n + 1}/{len(files)}", flush=True)
    arrays = {k: np.asarray(v) for k, v in out.items()}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **arrays)
    return arrays


def label_track(seq: str, fps: float) -> tuple[dict, dict, dict]:
    _, objects = read_sequence_labels(RAW / seq / "text_labels")
    by_frame = defaultdict(list)
    for o in objects:
        by_frame[o.frame].append(o)
    rng = {(o.uid, o.frame): float(np.hypot(o.x, o.y)) for o in objects}
    single, rate = {}, {}
    for f, objs in by_frame.items():
        if len(objs) == 1:
            o = objs[0]
            single[f] = rng[(o.uid, f)]
            a, b = (o.uid, f - RATE_HALF_WINDOW), (o.uid, f + RATE_HALF_WINDOW)
            if a in rng and b in rng:
                rate[f] = (rng[b] - rng[a]) * fps / (2 * RATE_HALF_WINDOW)
    return single, rate, by_frame


def compare(radar: dict, single: dict, rate: dict) -> tuple[list[dict], dict]:
    frames = radar["frame"]
    rows = []
    for tag in ("normal", "mirrored"):
        for lag in LAGS:
            err = [
                radar[f"r_{tag}"][i] - single[f + lag]
                for i, f in enumerate(frames)
                if f + lag in single
            ]
            if not err:
                continue
            e = np.asarray(err)
            rows.append(
                {
                    "direction": tag,
                    "label_frame_offset": lag,
                    "frames": len(e),
                    "median_abs_error_m": round(float(np.median(np.abs(e))), 3),
                    "mean_abs_error_m": round(float(np.mean(np.abs(e))), 3),
                    "median_error_m": round(float(np.median(e)), 3),
                    "share_within_0p5_m": round(float(np.mean(np.abs(e) <= 0.5)), 3),
                }
            )
    best = min(rows, key=lambda r: r["median_abs_error_m"])
    tag, lag = best["direction"], best["label_frame_offset"]
    pairs = [
        (radar[f"v_{tag}"][i], rate[f + lag])
        for i, f in enumerate(frames)
        if f + lag in rate and abs(rate[f + lag]) > 0.3
    ]
    v_r, v_l = (np.asarray(x) for x in zip(*pairs, strict=True))
    summary = dict(best)
    summary["speed_pairs"] = len(pairs)
    summary["speed_correlation"] = round(float(np.corrcoef(v_r, v_l)[0, 1]), 3)
    summary["speed_sign_agreement"] = round(float(np.mean(np.sign(v_r) == np.sign(v_l))), 3)
    return rows, summary


def plot_range_time(seq, radar, by_frame, cfg, pc, lag, mirrored, fps):
    use_style()
    r_axis = range_axis_m(cfg, pc)
    power = np.asarray(radar["power_db"])
    if mirrored:
        power = np.stack([mirror(p) for p in power])
    t = (radar["frame"] - radar["frame"][0]) / fps
    in_view = power[:, (r_axis >= pc.min_range_m) & (r_axis <= MAX_RANGE_M)]
    floor = np.median(in_view) + 3.0  # just above the noise floor, so empty cells stay light
    top = np.percentile(in_view, 99.7)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    im = ax.imshow(
        power.T,
        aspect="auto",
        cmap=MAP_CMAP,
        vmin=floor,
        vmax=top,
        extent=[t[0], t[-1], r_axis[0], r_axis[-1]],
    )
    seen = set()
    for f0 in radar["frame"][::4]:  # every 4th frame, so the radar trace stays visible
        for o in by_frame.get(f0 + lag, []):
            st = class_style(o.class_name)
            label = o.class_name if o.class_name not in seen else None
            seen.add(o.class_name)
            ax.plot(
                (f0 - radar["frame"][0]) / fps,
                np.hypot(o.x, o.y),
                st["marker"],
                ms=2.6,
                mfc="none",
                mec=st["color"],
                mew=0.7,
                label=label,
            )
    ax.set_ylim(0, MAX_RANGE_M)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Range (m)")
    ax.set_title(f"Moving-object energy against range and time, {seq}")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.set_label("Power (dB, relative)", color=INK_SECONDARY)
    cb.outline.set_visible(False)
    leg = ax.legend(loc="upper right", title="Labelled range", markerscale=2.5)
    leg.get_title().set_fontsize(8)
    FIGS.mkdir(parents=True, exist_ok=True)
    out = FIGS / f"range_time_{seq}.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out.relative_to(REPO)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sequences", nargs="+")
    args = ap.parse_args(argv)
    cfg = RadarConfig.from_yaml(REPO / "configs" / "radar.yaml")
    pc = ProcessingConfig.from_yaml(REPO / "configs" / "pipeline.yaml")
    fps = 1.0 / cfg.frame_period_s
    CHECKS.mkdir(parents=True, exist_ok=True)
    summaries = []
    for seq in args.sequences:
        radar = radar_track(seq, cfg, pc)
        single, rate, by_frame = label_track(seq, fps)
        print(
            f"{seq}: {len(radar['frame'])} radar frames, {len(single)} single-object label frames"
        )
        if len(single) >= 100:
            rows, summary = compare(radar, single, rate)
            with open(CHECKS / f"sync_{seq}.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
            summaries.append({"sequence": seq, **summary})
            print(f"  best: {summary}")
        else:
            print("  too few single-object frames for statistics")
        # Figures always use the settings in configs/pipeline.yaml, so all figures agree.
        plot_range_time(seq, radar, by_frame, cfg, pc, pc.label_frame_offset, pc.range_flip, fps)
    if summaries:
        with open(CHECKS / "sync_summary.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summaries[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(summaries)
    return 0


if __name__ == "__main__":
    sys.exit(main())
