"""Measure angle accuracy against the labels, and pick the antenna-array settings.

For every labelled object moving faster than 0.5 m/s, find its strongest moving cell in the
range-Doppler map (within 0.7 m of the labelled range, speed at least 0.3 m/s), then estimate
its azimuth with every combination of:
- virtual order: which transmitter's 4 antennas come first in the virtual array,
- delayed transmitter: which transmitter fires second in each chirp loop,
- correction: none, assume no speed wrap, or auto (pick no-wrap or wrap by the stronger peak),
- sign: whether positive angle means positive or negative x.
Each is compared with the labelled azimuth atan2(x, y) of the box centre.

Outputs:
- data/cache/angle_objects.csv: one row per object and setting (not in git)
- reports/checks/angle_summary.csv: errors per setting, overall and by speed band
- reports/checks/speed_wrap.csv: how often the auto correction calls a wrap, by labelled speed
"""

from __future__ import annotations

import argparse
import csv
import itertools
import sys
from pathlib import Path

import numpy as np

from radar_perception.cube import (
    ProcessingConfig,
    channel_power,
    doppler_fft,
    range_axis_m,
    range_fft,
    speed_axis_m_per_s,
)
from radar_perception.frames import frame_index, load_frame
from radar_perception.labels import (
    group_by_frame,
    label_azimuth_deg,
    label_range_m,
    range_rates,
    read_sequence_labels,
)
from radar_perception.mimo import doppler_bin_hz, estimate_angle, unwrap_speed
from radar_perception.radar_config import RadarConfig

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
CACHE = REPO / "data" / "cache"
CHECKS = REPO / "reports" / "checks"
MIN_LABEL_RATE = 0.5
RANGE_GATE_M = 0.7
ORDERS = ("tx0_first", "tx1_first")
DELAYED = (1, 0)
# none: no correction; no_wrap / auto: textbook TX2 motion-phase correction (auto also tests
# a wrap); leftover_pi: no motion-phase term, only the test between 0 and pi, for data whose
# TX2 phase was already removed with the measured speed.
MODES = ("none", "no_wrap", "auto", "leftover_pi")


def collect(seq, cfg, pc, writer):
    fps = 1.0 / cfg.frame_period_s
    r_axis = range_axis_m(cfg, pc)
    v_axis = speed_axis_m_per_s(cfg, pc)
    f_axis = doppler_bin_hz(pc.doppler_n_fft, cfg.loop_time_s)
    moving_cols = np.abs(v_axis) >= pc.min_speed_m_per_s
    _, objects = read_sequence_labels(RAW / seq / "text_labels")
    by_frame = group_by_frame(objects)
    rates = range_rates(objects, fps)
    files = sorted((RAW / seq / "radar_raw_frame").glob("*.mat"), key=frame_index)
    n_obj = 0
    for n, path in enumerate(files):
        f_label = frame_index(path) + pc.label_frame_offset
        objs = [
            o
            for o in by_frame.get(f_label, [])
            if abs(rates.get((o.uid, o.frame), 0.0)) >= MIN_LABEL_RATE
            and 1.5 <= label_range_m(o) <= 27.0
        ]
        if not objs:
            continue
        _, adc = load_frame(path)
        rd = doppler_fft(range_fft(adc, pc), pc)
        power = channel_power(rd)
        for o in objs:
            r_lab = label_range_m(o)
            rows_ok = np.abs(r_axis - r_lab) <= RANGE_GATE_M
            masked = np.where(rows_ok[:, None] & moving_cols[None, :], power, -np.inf)
            i, j = np.unravel_index(int(np.argmax(masked)), masked.shape)
            if not np.isfinite(masked[i, j]):
                continue
            n_obj += 1
            snap = rd[i, j]
            base = {
                "sequence": seq,
                "radar_frame": frame_index(path),
                "uid": o.uid,
                "class": o.class_name,
                "label_range_m": round(r_lab, 3),
                "label_azimuth_deg": round(label_azimuth_deg(o), 2),
                "label_rate_m_per_s": round(rates[(o.uid, o.frame)], 3),
                "cell_range_m": round(float(r_axis[i]), 3),
                "cell_speed_m_per_s": round(float(v_axis[j]), 4),
                "cell_power_db": round(float(10 * np.log10(power[i, j])), 2),
            }
            for order, delayed, mode in itertools.product(ORDERS, DELAYED, MODES):
                if mode in ("none", "leftover_pi") and delayed == 0:
                    continue  # the delayed transmitter does not change these two
                est = estimate_angle(
                    snap,
                    f_axis[j],
                    cfg.chirp_duration_s,
                    cfg.element_spacing_wavelengths,
                    n_fft=pc.angle_n_fft,
                    order=order,
                    delayed_tx=delayed,
                    sign=1,
                    mode="auto" if mode == "leftover_pi" else mode,
                    motion_phase=mode != "leftover_pi",
                )
                writer.writerow(
                    {
                        **base,
                        "order": order,
                        "delayed_tx": delayed,
                        "mode": mode,
                        "angle_deg": round(est["angle_deg"], 2),
                        "peak_db": round(10 * np.log10(est["peak_power"]), 2),
                        "wrapped": est["wrapped"],
                        "unwrapped_speed_m_per_s": round(
                            unwrap_speed(
                                float(v_axis[j]), bool(est["wrapped"]), cfg.max_speed_m_per_s
                            ),
                            3,
                        ),
                    }
                )
        if n % 150 == 0:
            print(f"  {seq}: frame {n + 1}/{len(files)}, {n_obj} objects so far", flush=True)
    return n_obj


def summarise(path: Path, v_max: float) -> None:
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for r in rows:
        groups.setdefault((r["order"], r["delayed_tx"], r["mode"]), []).append(r)
    out = []
    for (order, delayed, mode), g in sorted(groups.items()):
        est = np.array([float(r["angle_deg"]) for r in g])
        lab = np.array([float(r["label_azimuth_deg"]) for r in g])
        speed = np.abs(np.array([float(r["label_rate_m_per_s"]) for r in g]))
        for sign in (1, -1):
            err = sign * est - lab
            for band, sel in (
                ("all", np.ones_like(speed, bool)),
                ("below 3 m/s", speed < 3),
                ("3 m/s and above", speed >= 3),
            ):
                e = err[sel]
                if len(e) == 0:
                    continue
                out.append(
                    {
                        "order": order,
                        "delayed_tx": delayed,
                        "mode": mode,
                        "sign": sign,
                        "speed_band": band,
                        "objects": len(e),
                        "median_abs_error_deg": round(float(np.median(np.abs(e))), 2),
                        "median_error_deg": round(float(np.median(e)), 2),
                        "share_within_5_deg": round(float(np.mean(np.abs(e) <= 5)), 3),
                        "share_within_10_deg": round(float(np.mean(np.abs(e) <= 10)), 3),
                    }
                )
    CHECKS.mkdir(parents=True, exist_ok=True)
    with open(CHECKS / "angle_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    overall = sorted(
        (r for r in out if r["speed_band"] == "all"), key=lambda r: r["median_abs_error_deg"]
    )
    print("best settings (all moving objects):")
    for r in overall[:6]:
        print(f"  {r}")

    # Wrap calls by labelled speed, for both wrap tests (order tx0_first, TX index 1 delayed).
    bands = [(0.5, 3.0), (3.0, 6.0), (6.0, v_max), (v_max, 99.0)]
    wrap_rows = []
    for mode in ("auto", "leftover_pi"):
        sel = [
            r
            for r in rows
            if r["order"] == "tx0_first" and r["delayed_tx"] == "1" and r["mode"] == mode
        ]
        for lo, hi in bands:
            g = [r for r in sel if lo <= abs(float(r["label_rate_m_per_s"])) < hi]
            wrap_rows.append(
                {
                    "wrap_test": mode,
                    "labelled_speed_band_m_per_s": f"{lo:g} to {hi:.3g}",
                    "objects": len(g),
                    "called_wrapped": sum(r["wrapped"] == "True" for r in g),
                }
            )
    with open(CHECKS / "speed_wrap.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(wrap_rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(wrap_rows)
    print("speed wrap calls:", wrap_rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sequences", nargs="+")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args(argv)
    cfg = RadarConfig.from_yaml(REPO / "configs" / "radar.yaml")
    pc = ProcessingConfig.from_yaml(REPO / "configs" / "pipeline.yaml")
    path = CACHE / "angle_objects.csv"
    if not args.summary_only:
        CACHE.mkdir(parents=True, exist_ok=True)
        fields = [
            "sequence", "radar_frame", "uid", "class", "label_range_m", "label_azimuth_deg",
            "label_rate_m_per_s", "cell_range_m", "cell_speed_m_per_s", "cell_power_db",
            "order", "delayed_tx", "mode", "angle_deg", "peak_db", "wrapped",
            "unwrapped_speed_m_per_s",
        ]  # fmt: skip
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            w.writeheader()
            for seq in args.sequences:
                n = collect(seq, cfg, pc, w)
                print(f"{seq}: {n} moving labelled objects measured")
    summarise(path, cfg.max_speed_m_per_s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
