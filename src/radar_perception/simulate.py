"""Synthetic raw frames with targets at known range, speed and angle, for tests.

Each target adds, for every chirp of every transmitter and every receiver, the beat tone
exp(j (2 pi f_b t + 4 pi R(t_c) / lambda + 2 pi d n sin(theta))), where f_b = 2 S R / c, R(t_c)
is the range at the chirp's start time t_c (so motion shows up across chirps, including the
shift between TX1 and TX2), and n is the virtual-antenna index tx * n_rx + rx.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .radar_config import RadarConfig


@dataclass(frozen=True)
class Target:
    range_m: float
    speed_m_per_s: float = 0.0  # positive = moving away
    azimuth_deg: float = 0.0
    amplitude: float = 1.0


def simulate_frame(
    cfg: RadarConfig,
    targets: list[Target],
    noise_std: float = 0.0,
    dc_offset: complex = 0.0,
    seed: int = 0,
) -> np.ndarray:
    n, loops, n_rx, n_tx = cfg.adc_samples, cfg.loops, cfg.n_rx, cfg.n_tx
    t = np.arange(n) / cfg.sample_rate_hz
    adc = np.zeros((n, loops, n_rx, n_tx), dtype=complex)
    for tg in targets:
        f_beat = 2.0 * cfg.slope_hz_per_s * tg.range_m / cfg.speed_of_light
        fast = np.exp(2j * np.pi * f_beat * t)[:, None]
        sin_az = np.sin(np.radians(tg.azimuth_deg))
        for tx in range(n_tx):
            chirp_start = (np.arange(loops) * n_tx + tx) * cfg.chirp_duration_s
            r_t = tg.range_m + tg.speed_m_per_s * chirp_start
            slow = np.exp(4j * np.pi * r_t / cfg.wavelength_m)[None, :]
            for rx in range(n_rx):
                v_idx = tx * n_rx + rx
                spatial = np.exp(2j * np.pi * cfg.element_spacing_wavelengths * v_idx * sin_az)
                adc[:, :, rx, tx] += tg.amplitude * fast * slow * spatial
    if noise_std > 0:
        rng = np.random.default_rng(seed)
        adc += (
            noise_std
            / np.sqrt(2)
            * (rng.standard_normal(adc.shape) + 1j * rng.standard_normal(adc.shape))
        )
    return adc + dc_offset
