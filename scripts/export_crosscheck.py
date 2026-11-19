"""Export the Python results for one frame, for the independent MATLAB cross-check.

Writes reports/crosscheck/python_<sequence>_<frame>.mat with the range-Doppler map (dB), the
strongest moving cell (1-based indices, as MATLAB counts), the angle spectrum at that cell and
the axes. matlab/crosscheck_frame.m recomputes the same from the raw frame and compares.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import scipy.io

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
from radar_perception.mimo import angle_axis_deg, angle_spectrum, virtual_array
from radar_perception.radar_config import RadarConfig

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "reports" / "crosscheck"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequence", default="2019_04_30_mlms000")
    ap.add_argument("--frame", type=int, default=89)
    args = ap.parse_args(argv)
    cfg = RadarConfig.from_yaml(REPO / "configs" / "radar.yaml")
    pc = ProcessingConfig.from_yaml(REPO / "configs" / "pipeline.yaml")
    path = REPO / "data" / "raw" / args.sequence / "radar_raw_frame" / f"{args.frame:06d}.mat"
    _, adc = load_frame(path)

    rd = doppler_fft(range_fft(adc, pc), pc)
    power = channel_power(rd)
    r_axis = range_axis_m(cfg, pc)
    v_axis = speed_axis_m_per_s(cfg, pc)
    masked = np.where(
        (r_axis >= pc.min_range_m)[:, None] & (np.abs(v_axis) >= pc.min_speed_m_per_s)[None, :],
        power,
        -np.inf,
    )
    i, j = np.unravel_index(int(np.argmax(masked)), masked.shape)
    spec = angle_spectrum(virtual_array(rd[i, j], pc.virtual_order), pc.angle_n_fft)
    az = angle_axis_deg(pc.angle_n_fft, cfg.element_spacing_wavelengths, pc.angle_sign)

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"python_{args.sequence}_{args.frame}.mat"
    scipy.io.savemat(
        out,
        {
            "rd_db": to_db(power),
            "range_axis_m": r_axis,
            "speed_axis_m_per_s": v_axis,
            "peak_range_bin": i + 1,
            "peak_doppler_bin": j + 1,
            "peak_range_m": r_axis[i],
            "peak_speed_m_per_s": v_axis[j],
            "angle_spectrum_db": to_db(spec),
            "angle_axis_deg": az,
            "peak_angle_deg": az[int(np.argmax(spec))],
        },
    )
    print(
        f"wrote {out.relative_to(REPO)}: strongest moving cell at {r_axis[i]:.2f} m, "
        f"{v_axis[j]:+.2f} m/s, angle {az[int(np.argmax(spec))]:+.1f} deg "
        f"(bins {i + 1}, {j + 1} counted from 1)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
