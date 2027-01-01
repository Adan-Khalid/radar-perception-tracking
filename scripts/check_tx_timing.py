"""Does the second transmitter's motion phase need correcting in these recordings? (DECISIONS D22)

Recomputes the angle of every cached OS-CFAR point from the raw frames in three ways: as published
in v1.0.0 (no correction), with the textbook correction, and from one transmitter at a time, which
cannot contain the motion phase. Nothing is tuned and no tracking score is read.

Step 1 (about one minute per recording, resumable): data/cache/timing_<sequence>.npz
Step 2: reports/checks/tx_timing.csv (slopes with 95 % intervals over recordings),
        reports/checks/tx_timing_by_speed.csv, reports/figures/tx_timing.png
Usage: check_tx_timing.py [--sequences ...] [--angles-only]
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

from radar_perception.cube import ProcessingConfig
from radar_perception.frames import load_frame
from radar_perception.labels import (
    MAIN_CLASSES,
    label_azimuth_deg,
    label_range_m,
    range_rates,
    read_sequence_labels,
)
from radar_perception.mimo import compensate_tdm, doppler_bin_hz, estimate_angles
from radar_perception.plotting import INK_SECONDARY, use_style
from radar_perception.pointcloud import range_doppler_cube
from radar_perception.radar_config import RadarConfig
from radar_perception.tx_timing import (
    SLOPES,
    best_slope,
    jump_sums,
    one_transmitter_angle_deg,
    robust_slope,
    transmitter_jump,
)

REPO = Path(__file__).resolve().parents[1]
RAW, CACHE = REPO / "data" / "raw", REPO / "data" / "cache"
OUT, FIG = REPO / "reports" / "checks", REPO / "reports" / "figures"
DAYS = {"tune": "tuning days", "validate": "validation day", "test": "test day"}
ANGLES = {  # name in the table and the figure -> colour
    "labels": "#1baf7a",
    "published, no correction": "#6250d6",
    "with the correction": "#eda100",
}


def compute_angles(seq: str, cfg: RadarConfig, pc: ProcessingConfig) -> None:
    pts = dict(np.load(CACHE / f"points_{seq}_os.npz"))
    f_axis = doppler_bin_hz(pc.doppler_n_fft, cfg.loop_time_s)
    names = ("published", "corrected", "one", "jump", "expected")
    out = {k: np.zeros(len(pts["frame"])) for k in names}
    d, order = cfg.element_spacing_wavelengths, pc.virtual_order
    for k in np.unique(pts["frame"]):
        i = np.nonzero(pts["frame"] == k)[0]
        _, adc = load_frame(RAW / seq / "radar_raw_frame" / f"{int(k):06d}.mat")
        rb, db = pts["range_bin"][i].astype(int), pts["doppler_bin"][i].astype(int)
        snap, f_d = range_doppler_cube(adc, pc)[rb, db], f_axis[db]
        fixed = compensate_tdm(snap, f_d, cfg.chirp_duration_s, pc.delayed_tx)
        for name, s in (("published", snap), ("corrected", fixed)):
            out[name][i] = estimate_angles(
                s, f_d, cfg.chirp_duration_s, d, pc.angle_n_fft, order, pc.delayed_tx,
                pc.angle_sign, tdm_correction=False,
            )[0]  # fmt: skip
        out["one"][i] = one_transmitter_angle_deg(snap, d, order, pc.angle_sign)
        out["jump"][i] = transmitter_jump(snap, order)
        out["expected"][i] = 2 * np.pi * f_d * cfg.chirp_duration_s
    same = np.array_equal(out["published"], pts["angle_deg"])
    print(f"{seq}: {len(pts['frame'])} points, cached angles reproduced: {same}", flush=True)
    np.savez_compressed(CACHE / f"timing_{seq}.npz", **out)


def load(seq: str) -> tuple[dict, dict]:
    return (
        dict(np.load(CACHE / f"points_{seq}_os.npz")),
        dict(np.load(CACHE / f"timing_{seq}.npz")),
    )


def match_labels(seq: str, cfg: RadarConfig, offset: int) -> np.ndarray:
    """Per moving labelled object and frame, its strongest point: measured speed and, for each of
    ANGLES, the difference to the one-transmitter azimuth. Matched by range and speed, and by the
    one-transmitter azimuth within 25 degrees, so none of the compared angles decides a match."""
    pts, ang = load(seq)
    frame, v, rng = pts["frame"], pts["speed_m_per_s"], pts["range_m"]
    order = np.argsort(frame, kind="stable")
    frames, start = np.unique(frame[order], return_index=True)
    by_frame = dict(zip(frames.tolist(), np.split(order, start[1:]), strict=True))
    _, objects = read_sequence_labels(RAW / seq / "text_labels")
    rates = range_rates(objects, 1.0 / cfg.frame_period_s)
    rows = []
    for o in objects:
        rate, i = rates.get((o.uid, o.frame)), by_frame.get(o.frame - offset)
        if o.class_name not in MAIN_CLASSES or rate is None or i is None:
            continue
        if not 0.5 <= abs(rate) < 7.5:  # below the wrap, so the measured Doppler is the true one
            continue
        az = label_azimuth_deg(o)
        near = i[
            (np.abs(rng[i] - label_range_m(o)) < 1.0)
            & (np.abs(v[i] - rate) < 1.0)
            & (np.abs(v[i]) >= 0.3)
            & (np.abs(ang["one"][i] - az) < 25.0)
        ]
        if len(near):
            j = near[np.argmax(pts["snr_db"][near])]
            one = ang["one"][j]
            rows.append((v[j], az - one, ang["published"][j] - one, ang["corrected"][j] - one))
    return np.array(rows, dtype=float).reshape(-1, 4)


def analyse(split: dict, found: list[str], cfg: RadarConfig, offset: int):
    """Slopes with bootstrap intervals over recordings, and medians per 1 m/s of speed."""
    rng = np.random.default_rng(0)
    slopes, by_speed, constant = [], [], 0.0 + 0.0j
    for key, days in DAYS.items():
        seqs = [s for s in found if s[:10] in split[key]]
        sums, matched, n_points = [], [], 0
        for s in seqs:
            pts, ang = load(s)
            speed = np.abs(pts["speed_m_per_s"])
            use = (speed >= 1) & (speed < 7) & (pts["snr_db"] >= 10)
            sums.append(jump_sums(ang["jump"][use], ang["expected"][use]))
            matched.append(match_labels(s, cfg, offset))
            n_points += int(use.sum())
        constant += sum(sums)[int(np.argmin(np.abs(SLOPES - 1.0)))]
        draws = [rng.integers(0, len(seqs), len(seqs)) for _ in range(1000)]
        every = np.concatenate(matched)
        results = [(
            "phase jump between the transmitters (1 = motion phase present, 0 = removed)",
            best_slope(sum(sums)), [best_slope(sum(sums[i] for i in d)) for d in draws],
            "rad per rad", n_points,
        )]  # fmt: skip
        for c, name in enumerate(ANGLES, start=1):
            boot = []
            for d in draws[:300]:
                m = np.concatenate([matched[i] for i in d])
                boot.append(robust_slope(m[:, 0], m[:, c]))
            results.append((f"azimuth minus one-transmitter azimuth: {name}",
                            robust_slope(every[:, 0], every[:, c]), boot, "deg per m/s",
                            len(every)))  # fmt: skip
            for lo in range(-8, 8):
                q = every[(every[:, 0] >= lo) & (every[:, 0] < lo + 1), c]
                if len(q) >= 30:
                    by_speed.append({"days": days, "angle": name, "speed_m_per_s": lo + 0.5,
                                     "median_difference_deg": round(float(np.median(q)), 2),
                                     "objects": len(q)})  # fmt: skip
        for quantity, value, boot, unit, n in results:
            low, high = np.percentile(boot, [2.5, 97.5])
            slopes.append({"days": days, "recordings": len(seqs), "quantity": quantity,
                           "slope": round(value, 2), "ci_low": round(float(low), 2),
                           "ci_high": round(float(high), 2), "unit": unit, "n": n})  # fmt: skip
    return slopes, by_speed, float(np.angle(constant))


def plot(split: dict, found: list[str], by_speed: list[dict], constant: float) -> None:
    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), layout="constrained")
    edges = np.linspace(-1.4, 1.4, 15)
    for key, marker, color in (("tune", "o", "#2a78d6"), ("test", "s", "#eb6834")):
        x, y = [], []
        for s in (s for s in found if s[:10] in split[key]):
            pts, ang = load(s)
            use = (np.abs(pts["speed_m_per_s"]) >= 0.3) & (pts["snr_db"] >= 10)
            x.append(ang["expected"][use])
            y.append(ang["jump"][use] - constant)
        x, y = np.concatenate(x), np.concatenate(y)
        shown = []
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            q = y[(x >= lo) & (x < hi)]
            if len(q) >= 30:
                shown.append(((lo + hi) / 2, np.angle(np.exp(1j * q).mean())))
        axes[0].plot(*zip(*shown, strict=True), marker, ms=6, color=color,
                     label=f"measured, {DAYS[key]}")  # fmt: skip
    axes[0].plot(edges, edges, color=INK_SECONDARY, lw=1.2, label="motion phase in the samples")
    axes[0].plot(edges, 0 * edges, ":", color=INK_SECONDARY, lw=1.4, label="motion phase removed")
    axes[0].set_xlabel("Phase expected from the measured speed (rad)")
    axes[0].set_ylabel("Phase jump, constant part removed (rad)")
    axes[0].set_title("(a) The phase is there (no labels used)")
    axes[0].legend(loc="upper left")
    for name, color in ANGLES.items():
        q = [b for b in by_speed if b["days"] == DAYS["tune"] and b["angle"] == name]
        axes[1].plot([b["speed_m_per_s"] for b in q], [b["median_difference_deg"] for b in q],
                     "o-", ms=5, color=color, label=name)  # fmt: skip
    axes[1].set_xlabel("Measured radial speed (m/s), positive = moving away")
    axes[1].set_ylabel("Azimuth minus one-transmitter azimuth (deg)")
    axes[1].set_title("(b) Labels lean like the uncorrected angle (tuning days)")
    axes[1].legend(loc="upper left")
    fig.savefig(FIG / "tx_timing.png")
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequences", nargs="*", default=None)
    ap.add_argument("--angles-only", action="store_true")
    args = ap.parse_args(argv)
    cfg = RadarConfig.from_yaml(REPO / "configs" / "radar.yaml")
    pc = ProcessingConfig.from_yaml(REPO / "configs" / "pipeline.yaml")
    split = yaml.safe_load((REPO / "configs" / "split.yaml").read_text(encoding="utf-8"))
    found = sorted(p.stem[7:-3] for p in CACHE.glob("points_*_os.npz"))
    for seq in args.sequences or found:
        if not (CACHE / f"timing_{seq}.npz").exists():
            compute_angles(seq, cfg, pc)
    if args.angles_only:
        return 0
    slopes, by_speed, constant = analyse(split, found, cfg, pc.label_frame_offset)
    for name, table in (("tx_timing.csv", slopes), ("tx_timing_by_speed.csv", by_speed)):
        with open(OUT / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(table)
    for r in slopes:
        print(r)
    plot(split, found, by_speed, constant)
    print("wrote reports/checks/tx_timing*.csv and reports/figures/tx_timing.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
