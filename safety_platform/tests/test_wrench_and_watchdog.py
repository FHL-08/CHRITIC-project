"""Tests for WrenchProcessor validation, SafetyWatchdog gates, and Franka gravity boundary."""

from __future__ import annotations

import numpy as np
import pytest

from scic.control.core import SafetyCriticalImpedanceController
from scic.control.watchdog import SafetyFault, SafetyWatchdog, WatchdogConfig
from scic.control.wrench_processor import WrenchConfig, WrenchProcessor
from scic.dynamics.pinocchio_model import PinocchioDynamicsModel
from scic.hal.franka_backend import FrankaBackend
from scic.types import ControlCommand, RobotState, load_robot_config


def test_wrench_config_rejects_8_element_typo_and_non_orthogonal() -> None:
    with pytest.raises(ValueError, match="9 elements"):
        WrenchConfig.from_dicts(
            {"sensor_to_tool_axis_map": [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0]},
            {},
        )
    with pytest.raises(ValueError, match="orthogonal"):
        WrenchConfig.from_dicts(
            {"sensor_to_tool_axis_map": [2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]},
            {},
        )


def test_wrench_processor_tare_lever_arm_and_stale_fault() -> None:
    cfg = WrenchConfig.from_dicts(
        {
            "input_frame": "sensor",
            "sensor_to_tool_axis_map": [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            "sensor_origin_in_tool_m": [0.0, 0.0, -0.05],
            "environment_on_robot_scale": 1.0,
            "auto_tare_on_prepare": True,
            "tare_samples": 2,
            "low_pass_alpha": 1.0,
        },
        {"wrench_timeout_s": 0.1, "require_fresh_wrench": True},
    )
    proc = WrenchProcessor(cfg)
    assert not proc.add_tare_sample(np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0]))
    assert proc.add_tare_sample(np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0]))

    # Apply +10 N along sensor-Y -> maps to +10 N along tool-X; lever arm [0,0,-0.05] x [10,0,0] = [0,-0.5,0]
    raw = np.array([1.0, 12.0, 3.0, 0.0, 0.0, 0.0])
    wrench_base, valid = proc.process(raw, np.eye(3), wrench_age_s=0.01, use_measured_wrench=True)
    assert valid
    assert np.allclose(wrench_base[:3], [10.0, 0.0, 0.0], atol=1.0e-9)
    assert np.allclose(wrench_base[3:], [0.0, -0.5, 0.0], atol=1.0e-9)

    with pytest.raises(RuntimeError, match="stale"):
        proc.process(raw, np.eye(3), wrench_age_s=0.25, use_measured_wrench=True)


def test_watchdog_prepare_activate_rate_and_estop_gates() -> None:
    cfg = load_robot_config("franka_panda")
    dyn = PinocchioDynamicsModel(cfg.spec)
    ctrl = SafetyCriticalImpedanceController(cfg, dyn, variant="full")
    wd = SafetyWatchdog(cfg.spec, WatchdogConfig.from_control_dict(cfg.control))

    q0 = cfg.spec.q_home.copy()
    dq0 = np.zeros(7)
    st_ok = RobotState(0.0, q0, dq0, np.zeros(7), np.zeros(6))
    barriers = ctrl.evaluate_barriers(q0, dq0)
    assert float(np.min(barriers)) > 0.5
    preview = ctrl.preview(st_ok, 0.001)

    # Reject fast motion at prepare
    st_fast = RobotState(0.0, q0, np.full(7, 0.5), np.zeros(7), np.zeros(6))
    with pytest.raises(SafetyFault, match="max\\|dq\\|"):
        wd.check_prepare_gates(st_fast, barriers, preview)

    # Reject negative barrier at prepare
    with pytest.raises(SafetyFault, match="safe set"):
        wd.check_prepare_gates(st_ok, np.array([-0.1] + [0.5] * 6), preview)

    # Valid prepare -> check activate drift gate
    seed = wd.check_prepare_gates(st_ok, barriers, preview)
    st_drift = RobotState(0.01, q0 + 0.3, dq0, np.zeros(7), np.zeros(6))
    with pytest.raises(SafetyFault, match="joint drift"):
        wd.check_activate_gates(st_drift)
    wd.check_activate_gates(st_ok)

    # Torque-rate backstop (Franka 950 Nm/s -> 0.95 Nm per 1 ms)
    huge_cmd = ControlCommand(tau_total=seed + 10.0, qp_ok=True, diagnostics=preview.diagnostics)
    clamped = wd.filter_command(huge_cmd, 0.001)
    assert np.allclose(clamped - seed, 0.95, atol=1.0e-6)
    assert wd.rate_backstop_hits == 1

    wd.latch_estop("test")
    with pytest.raises(SafetyFault, match="E-STOP"):
        wd.validate_state(st_ok)


def test_franka_backend_subtracts_libfranka_gravity() -> None:
    cfg = load_robot_config("franka_panda")
    backend = FrankaBackend(cfg)
    g_fci = np.array([0.0, -4.0, -0.6, 22.0, 0.6, 2.3, 0.0])
    st = RobotState(0.0, cfg.spec.q_home.copy(), np.zeros(7), np.zeros(7), np.zeros(6), gravity_hw=g_fci)
    tau_total = g_fci + np.array([1.0, -2.0, 0.5, 0.0, 0.1, -0.1, 0.2])
    tau_fci = backend.compute_fci_torque(tau_total, st)
    assert np.allclose(tau_fci, [1.0, -2.0, 0.5, 0.0, 0.1, -0.1, 0.2])


def test_kinova_torque_message_is_joint_state_and_stalled_feedback_faults() -> None:
    import threading
    import time
    from types import SimpleNamespace
    from scic.hal.kinova_backend import KinovaRos2Backend
    from scic.runtime.runner import ControlRunner

    class _FakeJointState:
        def __init__(self) -> None:
            self.header = SimpleNamespace(stamp=None)
            self.name: list[str] = []
            self.effort: list[float] = []

    class _FakeClock:
        def now(self) -> SimpleNamespace:
            return SimpleNamespace(to_msg=lambda: "stamp-123")

    published: list[_FakeJointState] = []
    switched_modes: list[str] = []

    cfg = load_robot_config("kinova_gen3")
    backend = KinovaRos2Backend(cfg, compute_only=False)
    backend._joint_state_msg_cls = _FakeJointState
    backend._node = SimpleNamespace(get_clock=lambda: _FakeClock())
    backend._torque_pub = SimpleNamespace(publish=lambda msg: published.append(msg))
    backend._call_switch_mode = lambda mode: switched_modes.append(mode)  # type: ignore[method-assign]

    # 1. Verify JointState torque message structure matching kinova_follower.cpp
    tau = np.array([1.0, -2.0, 3.0, -4.0, 0.5, -0.5, 0.25])
    msg = backend.build_torque_message(tau)
    assert isinstance(msg, _FakeJointState)
    assert msg.header.stamp == "stamp-123"
    assert msg.name == list(cfg.spec.joint_names)
    assert np.allclose(msg.effort, tau)

    # 2. Verify stalled joint_states stops torque publication & triggers safe_stop("cartesian")
    runner = ControlRunner(backend, variant="full")
    runner.watchdog._q_prepare = cfg.spec.q_home.copy()
    runner.watchdog._tau_prev = np.zeros(7)
    runner._fsm_state = runner.fsm_state.ACTIVE  # type: ignore[assignment]

    # Seed one stale sample older than configured state_timeout_s (1.0 s)
    backend._q = cfg.spec.q_home.copy()
    backend._dq = np.zeros(7)
    backend._sample_seq = 1
    backend._last_processed_seq = 1
    backend._last_state_mono = time.monotonic() - 1.5
    backend._torque_enabled = True

    stop_ev = threading.Event()
    backend.run_control_loop(runner._on_step, stop_ev)

    assert len(published) == 0, "Stalled loop must NOT republish stale torque"
    assert runner.fsm_state.value == "FAULT"
    assert "Stale joint state" in (runner.fault_reason or "")
    assert switched_modes == ["cartesian"]


def test_runner_nan_and_bad_shape_state_does_not_crash() -> None:
    from scic.hal.newton_backend import NewtonBackend
    from scic.runtime.runner import ControlRunner

    cfg = load_robot_config("kinova_gen3")
    backend = NewtonBackend(cfg, device="cpu", verify_parity=False)
    backend.connect()
    runner = ControlRunner(backend, variant="full")
    runner._fsm_state = runner.fsm_state.ACTIVE  # type: ignore[assignment]

    # Feed NaN state -> must cleanly fault and return zero torque without crashing Pinocchio
    bad_nan = RobotState(0.01, np.full(7, np.nan), np.zeros(7), np.zeros(7), np.zeros(6))
    cmd, keep = runner._on_step(bad_nan, 0.001)
    assert not keep
    assert not cmd.qp_ok
    assert np.all(cmd.tau_total == 0.0)
    assert runner.fsm_state.value == "FAULT"

    # Subsequent call while already FAULT with wrong-shape state must also not crash
    bad_shape = RobotState(0.02, np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(6))
    cmd2, keep2 = runner._on_step(bad_shape, 0.001)
    assert not keep2
    assert np.all(cmd2.tau_total == 0.0)

