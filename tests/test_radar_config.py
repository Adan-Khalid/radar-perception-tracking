import dataclasses
import math
from pathlib import Path

import pytest

from radar_perception.radar_config import RadarConfig

REPO = Path(__file__).resolve().parents[1]
C = 299792458.0


@pytest.fixture(scope="module")
def cfg() -> RadarConfig:
    return RadarConfig.from_yaml(REPO / "configs" / "radar.yaml")


def test_settings_are_read_from_yaml(cfg):
    assert cfg.adc_samples == 128
    assert cfg.loops == 255
    assert (cfg.n_tx, cfg.n_rx) == (2, 4)
    assert cfg.slope_hz_per_s == pytest.approx(21e12)


def test_limits_match_hand_calculation(cfg):
    wavelength = C / 77e9
    sampled_bw = 21e12 * 128 / 4e6  # 672 MHz swept while the ADC samples
    loop = 2 * 60e-6  # TX1 then TX2

    assert cfg.wavelength_m == pytest.approx(wavelength)
    assert cfg.sampled_bandwidth_hz == pytest.approx(sampled_bw)
    assert cfg.range_resolution_m == pytest.approx(C / (2 * sampled_bw))
    assert cfg.max_range_m == pytest.approx(4e6 * C / (2 * 21e12))
    assert cfg.max_speed_m_per_s == pytest.approx(wavelength / (4 * loop))
    assert cfg.speed_resolution_m_per_s == pytest.approx(wavelength / (2 * 255 * loop))
    assert cfg.angle_resolution_deg == pytest.approx(math.degrees(2 / 8))


def test_published_values_are_reproduced(cfg):
    # The dataset paper quotes about 0.23 m, 0.065 m/s and about 15 degrees.
    assert cfg.range_resolution_m == pytest.approx(0.23, abs=0.01)
    assert cfg.speed_resolution_m_per_s == pytest.approx(0.065, abs=0.002)
    assert cfg.angle_resolution_deg == pytest.approx(15, abs=1)


def test_frame_fits_in_its_period(cfg):
    assert cfg.active_frame_time_s < cfg.frame_period_s


def test_real_sampling_halves_the_range(cfg):
    real = dataclasses.replace(cfg, complex_samples=False)
    assert real.max_range_m == pytest.approx(cfg.max_range_m / 2)
