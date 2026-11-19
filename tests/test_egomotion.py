import numpy as np
import pytest

from radar_perception.egomotion import design_matrix, fit_ego_velocity


def scene(vx, vy, n_still=60, n_moving=15, noise=0.04, seed=0):
    rng = np.random.default_rng(seed)
    a_still = rng.uniform(-60, 60, n_still)
    v_still = design_matrix(a_still) @ np.array([vx, vy]) + rng.normal(0, noise, n_still)
    a_mov = rng.uniform(-60, 60, n_moving)
    v_mov = rng.uniform(-7, 7, n_moving)
    return np.concatenate([a_still, a_mov]), np.concatenate([v_still, v_mov]), n_still


@pytest.mark.parametrize("vx, vy", [(0.0, 5.0), (0.4, 3.0), (-0.3, 7.5)])
def test_driving_radar_velocity_is_recovered(vx, vy):
    a, v, n_still = scene(vx, vy)
    fit = fit_ego_velocity(a, v)
    assert fit is not None
    assert fit.vx == pytest.approx(vx, abs=0.05)
    assert fit.vy == pytest.approx(vy, abs=0.05)
    assert fit.inliers[:n_still].mean() > 0.95  # still points recognised as still


def test_parked_radar_gives_zero():
    a, v, _ = scene(0.0, 0.0)
    fit = fit_ego_velocity(a, v)
    assert fit.speed < 0.05


def test_too_few_points():
    assert fit_ego_velocity(np.array([0.0, 10.0]), np.array([0.0, 0.0])) is None


def test_still_point_ahead_approaches_a_forward_moving_radar():
    # Straight ahead (0 degrees) while driving forward at 5 m/s: the world comes closer.
    assert (design_matrix(np.array([0.0])) @ np.array([0.0, 5.0]))[0] == pytest.approx(-5.0)
