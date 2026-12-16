"""Tests for Kinova Gen3 and Franka Panda assets, configs, and Pinocchio/Newton parity."""

from __future__ import annotations

import math
import numpy as np
import pytest

from scic.dynamics.pinocchio_model import PinocchioDynamicsModel
from scic.types import (
    PLATFORM_ROOT,
    load_robot_config,
    wrap_joint_diff,
)


@pytest.mark.parametrize("robot_name", ["kinova_gen3", "franka_panda"])
def test_config_and_visual_assets_exist(robot_name: str) -> None:
    cfg = load_robot_config(robot_name)
    spec = cfg.spec
    assert spec.ndof == 7
    assert spec.urdf_path.exists()
    assert len(spec.links_visual) >= 8
    for lv in spec.links_visual:
        rel = lv.mesh_url.lstrip("/")
        assert (PLATFORM_ROOT / rel).is_file(), f"Missing visual mesh for {lv.link_name}: {lv.mesh_url}"


def test_panda_asymmetric_bounds_and_kinova_continuous_wrap() -> None:
    panda = load_robot_config("franka_panda").spec
    assert all(panda.pos_limited_mask)
    assert not any(panda.continuous_joint_mask)
    # J4 [-3.0718, -0.0698] and J6 [-0.0175, 3.7525] must have non-zero midpoints
    assert np.isclose(panda.q_mid[3], 0.5 * (-3.0718 - 0.0698))
    assert np.isclose(panda.q_half[3], 0.5 * (-0.0698 + 3.0718))
    assert np.isclose(panda.q_mid[5], 0.5 * (-0.0175 + 3.7525))
    assert np.isclose(panda.q_half[5], 0.5 * (3.7525 + 0.0175))

    kinova = load_robot_config("kinova_gen3").spec
    assert kinova.continuous_joint_mask == (True, False, True, False, True, False, True)
    assert kinova.pos_limited_mask == (False, True, False, True, False, True, False)
    a = np.array([3.10, 0.5, -3.10, 0.2, 0.0, 0.1, 3.13])
    b = np.array([-3.10, 0.0, 3.10, 0.0, 0.0, 0.0, -3.13])
    diff = wrap_joint_diff(a, b, kinova.continuous_joint_mask)
    assert abs(diff[0] - (6.20 - 2.0 * math.pi)) < 1.0e-9
    assert abs(diff[1] - 0.5) < 1.0e-9
    assert abs(diff[2] - (-6.20 + 2.0 * math.pi)) < 1.0e-9
    assert abs(diff[6] - (6.26 - 2.0 * math.pi)) < 1.0e-9


@pytest.mark.parametrize("robot_name", ["kinova_gen3", "franka_panda"])
def test_pinocchio_newton_dynamics_parity(robot_name: str) -> None:
    cfg = load_robot_config(robot_name)
    model = PinocchioDynamicsModel(cfg.spec)
    errs = model.verify_newton_parity()
    assert errs["err_m"] < 1.0e-4
    assert errs["err_g"] < 1.0e-3
    assert errs["err_c"] < 1.0e-3
    assert errs["err_p"] < 1.0e-4

    poses = model.link_poses(cfg.spec.q_home)
    for lv in cfg.spec.links_visual:
        assert lv.link_name in poses
        assert len(poses[lv.link_name]["pos"]) == 3
        assert len(poses[lv.link_name]["quat_xyzw"]) == 4
