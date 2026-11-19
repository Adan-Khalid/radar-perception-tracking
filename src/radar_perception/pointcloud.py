"""From a raw frame to a point cloud: range, speed, angle, position and strength of detections."""

from __future__ import annotations

import numpy as np

from .cfar import CfarConfig, detect
from .cube import (
    ProcessingConfig,
    channel_power,
    doppler_fft,
    range_axis_m,
    range_fft,
    speed_axis_m_per_s,
)
from .mimo import doppler_bin_hz, estimate_angles
from .radar_config import RadarConfig

POINT_FIELDS = (
    "range_m",
    "speed_m_per_s",
    "angle_deg",
    "x_m",
    "y_m",
    "power_db",
    "snr_db",
    "range_bin",
    "doppler_bin",
    "wrapped",
)


def range_doppler_cube(adc: np.ndarray, pc: ProcessingConfig) -> np.ndarray:
    return doppler_fft(range_fft(adc, pc), pc)


def points_from_cube(
    rd: np.ndarray, cfg: RadarConfig, pc: ProcessingConfig, cfar: CfarConfig
) -> dict[str, np.ndarray]:
    """CFAR on the summed power, then the angle of every detected cell."""
    power = channel_power(rd)
    hits, level = detect(power, cfar)
    r_axis = range_axis_m(cfg, pc)
    hits[r_axis < pc.min_range_m, :] = False
    i, j = np.nonzero(hits)
    angles, wrapped = estimate_angles(
        rd[i, j],
        doppler_bin_hz(pc.doppler_n_fft, cfg.loop_time_s)[j],
        cfg.chirp_duration_s,
        cfg.element_spacing_wavelengths,
        n_fft=pc.angle_n_fft,
        order=pc.virtual_order,
        delayed_tx=pc.delayed_tx,
        sign=pc.angle_sign,
        tdm_correction=pc.tdm_correction,
    )
    rng = r_axis[i]
    theta = np.radians(angles)
    return {
        "range_m": rng,
        "speed_m_per_s": speed_axis_m_per_s(cfg, pc)[j],
        "angle_deg": angles,
        "x_m": rng * np.sin(theta),
        "y_m": rng * np.cos(theta),
        "power_db": 10 * np.log10(power[i, j]),
        "snr_db": 10 * np.log10(power[i, j] / level[i, j]),
        "range_bin": i,
        "doppler_bin": j,
        "wrapped": wrapped,
    }
