from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import find_peaks

from radar_perception.cube import (
    ProcessingConfig,
    channel_power,
    moving_range_power,
    range_axis_m,
    range_doppler_power,
    range_fft,
    speed_axis_m_per_s,
)
from radar_perception.radar_config import RadarConfig
from radar_perception.simulate import Target, simulate_frame

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cfg():
    return RadarConfig.from_yaml(REPO / "configs" / "radar.yaml")


@pytest.fixture(scope="module")
def pc():
    return ProcessingConfig()


def peak(cfg, pc, adc):
    rd = range_doppler_power(adc, pc)
    i, j = np.unravel_index(np.argmax(rd), rd.shape)
    return range_axis_m(cfg, pc)[i], speed_axis_m_per_s(cfg, pc)[j]


@pytest.mark.parametrize("r, v", [(10.0, 2.0), (4.3, -1.2), (22.7, 0.4), (15.0, -6.5)])
def test_target_found_at_its_range_and_speed(cfg, pc, r, v):
    rng_found, v_found = peak(cfg, pc, simulate_frame(cfg, [Target(r, v)]))
    assert abs(rng_found - r) <= cfg.range_resolution_m
    assert abs(v_found - v) <= cfg.speed_resolution_m_per_s


def test_speed_beyond_the_limit_wraps_around(cfg, pc):
    v_true = 10.0  # above the +-8.1 m/s limit
    _, v_found = peak(cfg, pc, simulate_frame(cfg, [Target(12.0, v_true)]))
    assert abs(v_found - (v_true - 2 * cfg.max_speed_m_per_s)) <= cfg.speed_resolution_m_per_s


def test_two_targets_both_show_up(cfg, pc):
    adc = simulate_frame(cfg, [Target(6.0, 1.0), Target(15.0, -2.0, amplitude=0.5)])
    profile = channel_power(range_fft(adc, pc)).sum(axis=1)
    peaks, _ = find_peaks(profile)  # local maxima, so one target's main lobe counts once
    top2 = np.sort(range_axis_m(cfg, pc)[peaks[np.argsort(profile[peaks])[-2:]]])
    assert abs(top2[0] - 6.0) <= cfg.range_resolution_m
    assert abs(top2[1] - 15.0) <= cfg.range_resolution_m


def test_dc_offset_is_removed(cfg, pc):
    adc = simulate_frame(cfg, [Target(8.0, 1.5)], dc_offset=50 + 20j)
    rng_found, _ = peak(cfg, pc, adc)
    assert abs(rng_found - 8.0) <= cfg.range_resolution_m


def test_mirrored_data_is_recovered_by_the_sign_settings(cfg, pc):
    # Conjugating the samples mirrors both the beat tone and the Doppler phase.
    adc = np.conj(simulate_frame(cfg, [Target(9.0, 2.5)]))
    flipped = replace(pc, range_flip=True, doppler_sign=-1)
    rng_found, v_found = peak(cfg, flipped, adc)
    assert abs(rng_found - 9.0) <= cfg.range_resolution_m
    assert abs(v_found - 2.5) <= cfg.speed_resolution_m_per_s


def test_moving_power_ignores_still_objects(cfg, pc):
    adc = simulate_frame(cfg, [Target(5.0, 0.0, amplitude=10.0), Target(12.0, 1.0)])
    p = moving_range_power(range_fft(adc, pc))
    assert abs(range_axis_m(cfg, pc)[np.argmax(p)] - 12.0) <= cfg.range_resolution_m


def test_pipeline_config_holds_the_measured_settings():
    pc = ProcessingConfig.from_yaml(REPO / "configs" / "pipeline.yaml")
    assert (pc.range_flip, pc.doppler_sign, pc.label_frame_offset) == (False, 1, 0)
    assert (pc.virtual_order, pc.delayed_tx, pc.angle_sign) == ("tx0_first", 1, 1)
    assert pc.tdm_correction is False
