"""Per-track features for classification: micro-Doppler profiles and window statistics.

Micro-Doppler: a walking person's arms and legs move faster and slower than the body, a cyclist's
pedals and wheels add their own speeds, and a car's body is rigid. So the Doppler spectrum of a
single object, frame after frame, carries a signature of what it is. To get one object's
spectrum out of a busy scene:

1. take the range-Doppler cube with still clutter removed (mean over chirp loops subtracted),
2. keep the range bins around the track's range,
3. steer the 8-antenna array towards the track's azimuth (beamforming): multiply each antenna
   by the conjugate of the phase a target at that angle would produce, and sum. Objects at the
   same range but another angle add up out of phase and are suppressed,
4. sum the power over those range bins: one Doppler profile per frame.

Stacking 30 frames (1 s) of profiles gives a micro-Doppler patch (time x speed).
"""

from __future__ import annotations

import numpy as np

from .cube import ProcessingConfig, doppler_fft, range_fft
from .mimo import virtual_array
from .radar_config import RadarConfig


def moving_cube(adc: np.ndarray, pc: ProcessingConfig) -> np.ndarray:
    """Range-Doppler cube (range, Doppler, rx, tx) with the zero-speed part removed."""
    rc = range_fft(adc, pc)
    return doppler_fft(rc - rc.mean(axis=1, keepdims=True), pc)


def steering_vector(angle_deg: float, n_virtual: int, spacing: float, sign: int = 1) -> np.ndarray:
    """Phases a target at this azimuth produces on the virtual antennas (simulator convention)."""
    n = np.arange(n_virtual)
    return np.exp(2j * np.pi * spacing * n * np.sin(np.radians(sign * angle_deg)))


def doppler_profile(
    cube: np.ndarray,
    range_m: float,
    angle_deg: float,
    cfg: RadarConfig,
    pc: ProcessingConfig,
    half_bins: int = 2,
) -> np.ndarray:
    """Power against Doppler bin of the object at (range, azimuth). cube from moving_cube()."""
    centre = int(round(range_m / cfg.range_resolution_m))
    bins = np.arange(max(centre - half_bins, 0), min(centre + half_bins + 1, cube.shape[0]))
    virt = virtual_array(cube[bins], pc.virtual_order)  # (n_bins, n_doppler, 8)
    a = steering_vector(angle_deg, virt.shape[-1], cfg.element_spacing_wavelengths, pc.angle_sign)
    beam = virt @ np.conj(a) / len(a)
    return np.sum(np.abs(beam) ** 2, axis=0)


def profile_db(power: np.ndarray, floor_db: float = -40.0) -> np.ndarray:
    """Profile in dB relative to its own peak, clipped at floor_db."""
    db = 10 * np.log10(np.maximum(power, 1e-30) / max(float(power.max()), 1e-30))
    return np.maximum(db, floor_db)


def bandwidth_m_per_s(
    profile_rel_db: np.ndarray, below_peak_db: float, bin_m_per_s: float
) -> float:
    """Width of the speed band within below_peak_db of the profile peak (all bins counted)."""
    return float(np.sum(profile_rel_db >= -below_peak_db) * bin_m_per_s)


WINDOW_FEATURES = (
    "radial_speed_abs_mean",
    "ground_speed_mean",
    "ground_speed_std",
    "speed_spread_mean",
    "speed_spread_max",
    "points_mean",
    "extent_mean",
    "extent_max",
    "power_r4_mean",
    "bandwidth_10db_mean",
    "bandwidth_20db_mean",
)


def window_features(rows: dict, bin_m_per_s: float) -> np.ndarray:
    """Summary of one track window. rows: arrays over the window's frames with keys
    radial_speed, vx, vy, speed_spread, points, extent, power_db, range_m, profile (frames x bins,
    relative dB)."""
    ground = np.hypot(rows["vx"], rows["vy"])
    power_r4 = rows["power_db"] + 40 * np.log10(np.maximum(rows["range_m"], 0.5))
    bw10 = [bandwidth_m_per_s(p, 10.0, bin_m_per_s) for p in rows["profile"]]
    bw20 = [bandwidth_m_per_s(p, 20.0, bin_m_per_s) for p in rows["profile"]]
    return np.array([
        np.mean(np.abs(rows["radial_speed"])), np.mean(ground), np.std(ground),
        np.mean(rows["speed_spread"]), np.max(rows["speed_spread"]),
        np.mean(rows["points"]), np.mean(rows["extent"]), np.max(rows["extent"]),
        np.mean(power_r4), np.mean(bw10), np.mean(bw20),
    ])  # fmt: skip
