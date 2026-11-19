from pathlib import Path

import numpy as np
import pytest

from radar_perception.cube import ProcessingConfig, speed_axis_m_per_s
from radar_perception.features import (
    WINDOW_FEATURES,
    bandwidth_m_per_s,
    doppler_profile,
    moving_cube,
    profile_db,
    window_features,
)
from radar_perception.radar_config import RadarConfig
from radar_perception.simulate import Target, simulate_frame

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cfg():
    return RadarConfig.from_yaml(REPO / "configs" / "radar.yaml")


def test_beam_picks_the_object_at_its_angle(cfg):
    pc = ProcessingConfig()
    # Two objects at the same range, different angles and speeds.
    adc = simulate_frame(cfg, [Target(10.0, 2.0, -25.0), Target(10.0, -3.0, 20.0)])
    cube = moving_cube(adc, pc)
    v = speed_axis_m_per_s(cfg, pc)
    for az, speed, other in ((-25.0, 2.0, -3.0), (20.0, -3.0, 2.0)):
        p = doppler_profile(cube, 10.0, az, cfg, pc)
        assert abs(v[np.argmax(p)] - speed) <= cfg.speed_resolution_m_per_s
        own = p[np.argmin(np.abs(v - speed))]
        leak = p[np.argmin(np.abs(v - other))]
        assert 10 * np.log10(own / leak) > 10.0  # the other object is suppressed by the beam


def test_still_objects_are_removed(cfg):
    pc = ProcessingConfig()
    adc = simulate_frame(cfg, [Target(8.0, 0.0, 0.0, amplitude=20.0), Target(8.0, 1.5, 0.0)])
    p = doppler_profile(moving_cube(adc, pc), 8.0, 0.0, cfg, pc)
    v = speed_axis_m_per_s(cfg, pc)
    assert abs(v[np.argmax(p)] - 1.5) <= cfg.speed_resolution_m_per_s


def test_profile_db_and_bandwidth():
    p = np.array([1e-6, 0.05, 0.2, 1.0, 0.2, 0.05, 1e-6])
    db = profile_db(p, floor_db=-40)
    assert db.max() == 0 and db.min() == -40
    assert bandwidth_m_per_s(db, 10.0, 0.1) == pytest.approx(0.3)  # 0.2 is -7 dB, 0.05 is -13 dB
    assert bandwidth_m_per_s(db, 20.0, 0.1) == pytest.approx(0.5)


def test_window_features_shape():
    n = 30
    rows = {
        "radial_speed": np.full(n, -1.2), "vx": np.full(n, 0.3), "vy": np.full(n, -1.2),
        "speed_spread": np.full(n, 0.6), "points": np.full(n, 4.0), "extent": np.full(n, 0.4),
        "power_db": np.full(n, 70.0), "range_m": np.full(n, 10.0),
        "profile": np.full((n, 255), -40.0),
    }  # fmt: skip
    f = window_features(rows, 0.0636)
    assert f.shape == (len(WINDOW_FEATURES),)
    assert f[0] == pytest.approx(1.2)
    assert f[8] == pytest.approx(70.0 + 40.0)
