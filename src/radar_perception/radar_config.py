"""Chirp settings of the recordings and the radar limits they imply.

All limits follow from the standard FMCW relations:

- a target at range R gives a beat tone f_b = S * 2R / c (S is the chirp slope),
- the sampled bandwidth is B = S * N / fs (N samples at rate fs), so range resolution is c / 2B,
- the highest beat tone the ADC can hold is fs (complex samples) or fs / 2 (real samples),
- the phase of a target moves by 4 pi v Tc / lambda from one chirp loop to the next, so speed
  is unambiguous while that step stays within +-pi, giving v_max = lambda / (4 Tc),
- a uniform array of N virtual elements at half-wavelength spacing resolves about 2 / N radians
  at boresight.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class RadarConfig:
    start_frequency_hz: float
    swept_bandwidth_hz: float
    slope_hz_per_s: float
    chirp_duration_s: float
    adc_samples: int
    sample_rate_hz: float
    complex_samples: bool
    loops: int
    frame_period_s: float
    n_tx: int
    n_rx: int
    element_spacing_wavelengths: float
    speed_of_light: float

    @classmethod
    def from_yaml(cls, path: str | Path) -> RadarConfig:
        with open(path, encoding="utf-8") as f:
            d = yaml.safe_load(f)
        return cls(
            start_frequency_hz=float(d["carrier"]["start_frequency_hz"]),
            swept_bandwidth_hz=float(d["carrier"]["swept_bandwidth_hz"]),
            slope_hz_per_s=float(d["carrier"]["slope_hz_per_s"]),
            chirp_duration_s=float(d["chirp"]["duration_s"]),
            adc_samples=int(d["chirp"]["adc_samples"]),
            sample_rate_hz=float(d["chirp"]["sample_rate_hz"]),
            complex_samples=bool(d["chirp"]["complex_samples"]),
            loops=int(d["frame"]["loops"]),
            frame_period_s=float(d["frame"]["period_s"]),
            n_tx=int(d["antennas"]["n_tx"]),
            n_rx=int(d["antennas"]["n_rx"]),
            element_spacing_wavelengths=float(d["antennas"]["element_spacing_wavelengths"]),
            speed_of_light=float(d["physics"]["speed_of_light_m_per_s"]),
        )

    @property
    def wavelength_m(self) -> float:
        return self.speed_of_light / self.start_frequency_hz

    @property
    def sampled_bandwidth_hz(self) -> float:
        """Bandwidth swept while the ADC is sampling (sets the range resolution)."""
        return self.slope_hz_per_s * self.adc_samples / self.sample_rate_hz

    @property
    def range_resolution_m(self) -> float:
        return self.speed_of_light / (2.0 * self.sampled_bandwidth_hz)

    @property
    def max_beat_frequency_hz(self) -> float:
        return self.sample_rate_hz if self.complex_samples else self.sample_rate_hz / 2.0

    @property
    def max_range_m(self) -> float:
        return self.max_beat_frequency_hz * self.speed_of_light / (2.0 * self.slope_hz_per_s)

    @property
    def loop_time_s(self) -> float:
        """Time between two chirps from the same transmitter (TX1 and TX2 take turns)."""
        return self.n_tx * self.chirp_duration_s

    @property
    def max_speed_m_per_s(self) -> float:
        return self.wavelength_m / (4.0 * self.loop_time_s)

    @property
    def speed_resolution_m_per_s(self) -> float:
        return self.wavelength_m / (2.0 * self.loops * self.loop_time_s)

    @property
    def n_virtual(self) -> int:
        return self.n_tx * self.n_rx

    @property
    def angle_resolution_deg(self) -> float:
        """Approximate boresight resolution of the virtual array: lambda / (N d)."""
        return math.degrees(1.0 / (self.n_virtual * self.element_spacing_wavelengths))

    @property
    def active_frame_time_s(self) -> float:
        return self.loops * self.loop_time_s

    def limits(self) -> dict[str, float]:
        """The derived limits, in the units used in the docs."""
        return {
            "wavelength_mm": self.wavelength_m * 1e3,
            "sampled_bandwidth_mhz": self.sampled_bandwidth_hz / 1e6,
            "range_resolution_m": self.range_resolution_m,
            "max_range_m": self.max_range_m,
            "loop_time_us": self.loop_time_s * 1e6,
            "max_speed_m_per_s": self.max_speed_m_per_s,
            "speed_resolution_m_per_s": self.speed_resolution_m_per_s,
            "n_virtual": float(self.n_virtual),
            "angle_resolution_deg": self.angle_resolution_deg,
            "active_frame_time_ms": self.active_frame_time_s * 1e3,
            "frame_period_ms": self.frame_period_s * 1e3,
        }
