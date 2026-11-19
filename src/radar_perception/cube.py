"""Range and Doppler processing of one raw frame.

A frame is adc[sample, loop, rx, tx]: 128 complex samples per chirp, 255 chirp loops,
4 receivers, 2 transmitters taking turns.

Range: within one chirp, a target at range R is a tone at f_b = 2 S R / c, so an FFT along the
samples turns each chirp into a range profile. A window first keeps a strong target's sidelobes
from hiding weak ones nearby.

Doppler: from one loop to the next, the same target's phase advances by 4 pi v Tc / lambda, so a
second FFT along the loops turns each range bin into a speed spectrum.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy.signal import get_window

from .radar_config import RadarConfig


@dataclass(frozen=True)
class ProcessingConfig:
    range_window: str = "hann"
    range_n_fft: int = 128
    remove_dc: bool = True
    range_flip: bool = False
    min_range_m: float = 1.0
    doppler_window: str = "hann"
    doppler_n_fft: int = 255
    doppler_sign: int = 1
    label_frame_offset: int = 0
    angle_n_fft: int = 256
    virtual_order: str = "tx0_first"
    delayed_tx: int = 1
    angle_sign: int = 1
    tdm_correction: bool = True
    min_speed_m_per_s: float = 0.3

    @classmethod
    def from_yaml(cls, path: str | Path) -> ProcessingConfig:
        with open(path, encoding="utf-8") as f:
            d = yaml.safe_load(f)
        a = d.get("angle", {})
        return cls(
            angle_n_fft=int(a.get("n_fft", 256)),
            virtual_order=str(a.get("virtual_order", "tx0_first")),
            delayed_tx=int(a.get("delayed_tx", 1)),
            angle_sign=int(a.get("sign", 1)),
            tdm_correction=bool(a.get("tdm_correction", True)),
            min_speed_m_per_s=float(a.get("min_speed_m_per_s", 0.3)),
            range_window=d["range"]["window"],
            range_n_fft=int(d["range"]["n_fft"]),
            remove_dc=bool(d["range"]["remove_dc"]),
            range_flip=bool(d["range"]["flip"]),
            min_range_m=float(d["range"]["min_range_m"]),
            doppler_window=d["doppler"]["window"],
            doppler_n_fft=int(d["doppler"]["n_fft"]),
            doppler_sign=int(d["doppler"]["sign"]),
            label_frame_offset=int(d["frame_alignment"]["label_frame_offset"]),
        )


def _window(name: str, n: int, ndim: int, axis: int) -> np.ndarray:
    shape = [1] * ndim
    shape[axis] = n
    return get_window(name, n, fftbins=True).reshape(shape)


def range_fft(adc: np.ndarray, pc: ProcessingConfig) -> np.ndarray:
    """FFT along the samples of every chirp (axis 0). Output keeps the other axes."""
    x = adc - adc.mean(axis=0, keepdims=True) if pc.remove_dc else adc
    w = _window(pc.range_window, x.shape[0], x.ndim, 0)
    spec = np.fft.fft(x * w, n=pc.range_n_fft, axis=0)
    if pc.range_flip:  # use the mirrored (negative-frequency) half: bin k <- bin -k
        spec = np.roll(spec[::-1], 1, axis=0)
    return spec


def range_axis_m(cfg: RadarConfig, pc: ProcessingConfig) -> np.ndarray:
    beat = np.arange(pc.range_n_fft) * cfg.sample_rate_hz / pc.range_n_fft
    return beat * cfg.speed_of_light / (2.0 * cfg.slope_hz_per_s)


def doppler_fft(range_cube: np.ndarray, pc: ProcessingConfig) -> np.ndarray:
    """FFT along the chirp loops (axis 1), zero speed moved to the centre."""
    w = _window(pc.doppler_window, range_cube.shape[1], range_cube.ndim, 1)
    spec = np.fft.fft(range_cube * w, n=pc.doppler_n_fft, axis=1)
    return np.fft.fftshift(spec, axes=1)


def speed_axis_m_per_s(cfg: RadarConfig, pc: ProcessingConfig) -> np.ndarray:
    """Radial speed of each Doppler bin; with sign +1, positive means moving away."""
    doppler_hz = np.fft.fftshift(np.fft.fftfreq(pc.doppler_n_fft, d=cfg.loop_time_s))
    return pc.doppler_sign * doppler_hz * cfg.wavelength_m / 2.0


def channel_power(cube: np.ndarray) -> np.ndarray:
    """Sum of |x|^2 over the receive and transmit axes (non-coherent combining)."""
    return np.sum(np.abs(cube) ** 2, axis=tuple(range(2, cube.ndim)))


def range_doppler_power(adc: np.ndarray, pc: ProcessingConfig) -> np.ndarray:
    """Range-Doppler power map, shape (range bins, Doppler bins)."""
    return channel_power(doppler_fft(range_fft(adc, pc), pc))


def moving_range_power(range_cube: np.ndarray) -> np.ndarray:
    """Power per range bin after removing what does not change from loop to loop.

    Subtracting the mean over loops removes the zero-speed part (walls, parked cars, the
    radar's own leakage), so what is left in each range bin comes from moving objects.
    """
    moving = range_cube - range_cube.mean(axis=1, keepdims=True)
    return np.sum(np.abs(moving) ** 2, axis=tuple(range(1, moving.ndim)))


def to_db(power: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(power, floor))
