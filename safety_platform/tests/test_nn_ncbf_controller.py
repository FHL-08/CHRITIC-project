"""Comprehensive tests for verified NN-NCBF-QP controller, d_c instability reproduction, and 1 kHz timing."""

from __future__ import annotations

from dataclasses import replace
import time

import numpy as np
import pytest

from scic.control.core import SafetyCriticalImpedanceController, validate_mfcq_feasibility
from scic.control.nn_approximator import ShlNeuralNetwork, ShlNnConfig
from scic.control.qp_solver import ExactPenaltyQpSolver
from scic.dynamics.pinocchio_model import PinocchioDynamicsModel
from scic.hal.newton_backend import NewtonBackend
from scic.types import AVAILABLE_VARIANTS, load_robot_config


def test_shl_nn_bounded_basis_and_gamma_projection_invariance() -> None:
    nn = ShlNeuralNetwork(ShlNnConfig(ndof=7, num_neurons=64, theta_bound=10.0, eps_theta=1.0, seed=42))
    rng = np.random.default_rng(7)
    for _ in range(50):
        q = rng.uniform(-100.0, 100.0, size=7)
        dq = rng.uniform(-1e4, 1e4, size=7)
        xi = rng.uniform(-1e4, 1e4, size=7)
        _, phi = nn.predict(q, dq, xi)
        assert float(np.linalg.norm(phi)) <= 1.0 + 1.0e-12

    # Drive weights with extreme learning error -> must stay inside ||W_j||_2 <= Theta + eps_theta
    r_huge = np.full(7, -500.0)
    for _ in range(500):
        nn.step_update(phi, r_huge, 0.001)
    col_norms = np.linalg.norm(nn.W, axis=0)
    assert np.all(col_norms <= 11.0 + 1.0e-9)
    assert nn.frobenius_norm > 0.0


def test_qp_solver_bypass_active_and_soft_torque_slack() -> None:
    qp = ExactPenaltyQpSolver(ndof=7, rho=1000.0, eps_s=1.0e-6)
    M = np.eye(7) * 0.5
    tau_base = np.zeros(7)
    ddq_lo = np.full(7, -20.0)
    ddq_hi = np.full(7, 20.0)
    tau_lo = np.full(7, -30.0)
    tau_hi = np.full(7, 30.0)

    # 1. Unconstrained feasible -> exact bypass
    res_bp = qp.solve(
        ddq_nom=np.ones(7) * 2.0,
        ddq_lo=ddq_lo,
        ddq_hi=ddq_hi,
        mass_matrix=M,
        tau_base=tau_base,
        tau_lo_eff=tau_lo,
        tau_hi_eff=tau_hi,
    )
    assert res_bp.qp_ok and res_bp.bypassed and res_bp.status == "bypass"
    assert np.allclose(res_bp.ddq_cmd, 2.0)
    assert np.allclose(res_bp.slack, 0.0)

    # 2. Active CBF box constraint -> OSQP solves with zero slack
    res_cbf = qp.solve(
        ddq_nom=np.ones(7) * 30.0,
        ddq_lo=ddq_lo,
        ddq_hi=ddq_hi,
        mass_matrix=M,
        tau_base=tau_base,
        tau_lo_eff=tau_lo,
        tau_hi_eff=tau_hi,
    )
    assert res_cbf.qp_ok and not res_cbf.bypassed
    assert np.all(res_cbf.ddq_cmd <= ddq_hi + 1.0e-5)
    assert float(np.max(res_cbf.slack)) < 1.0e-4

    # 3. Torque conflict vs hard NCBF box -> hard NCBF strictly preserved, slack > 0 absorbs torque excess
    res_slack = qp.solve(
        ddq_nom=np.ones(7) * 10.0,
        ddq_lo=np.ones(7) * 8.0,
        ddq_hi=np.ones(7) * 12.0,
        mass_matrix=np.eye(7) * 5.0,
        tau_base=np.zeros(7),
        tau_lo_eff=np.full(7, -10.0),
        tau_hi_eff=np.full(7, 10.0),
    )
    assert res_slack.qp_ok
    assert np.all(res_slack.ddq_cmd >= 8.0 - 1.0e-4)
    assert float(np.min(res_slack.slack)) > 25.0

    # 4. Inverted NCBF box -> explicitly flags mfcq_violated (never silently swaps)
    res_inv = qp.solve(
        ddq_nom=np.zeros(7),
        ddq_lo=np.full(7, 5.0),
        ddq_hi=np.full(7, -5.0),
        mass_matrix=M,
        tau_base=tau_base,
        tau_lo_eff=tau_lo,
        tau_hi_eff=tau_hi,
    )
    assert res_inv.mfcq_violated
    assert not res_inv.qp_ok
    assert res_inv.status == "mfcq_violated"


@pytest.mark.parametrize("robot_name", ["kinova_gen3", "franka_panda"])
def test_mfcq_validation_passes_default_and_rejects_wang_margin(robot_name: str) -> None:
    cfg = load_robot_config(robot_name)
    report = validate_mfcq_feasibility(
        cfg.spec, power_l=6, gamma_v=10.0, gamma_p=10.0, alpha_o=40.0, ddq_marg=2.70
    )
    assert report["min_q13_clearance"] > 0.0
    assert report["min_q24_clearance"] > 0.0

    # Kinova J4 Q24 limit is 7.41 / 2 = 3.705 rad/s^2 -> Wang-2023 margin 5.20 rad/s^2 must be rejected!
    if robot_name == "kinova_gen3":
        with pytest.raises(ValueError, match="Q2/Q4 MFCQ"):
            validate_mfcq_feasibility(
                cfg.spec, power_l=6, gamma_v=10.0, gamma_p=10.0, alpha_o=40.0, ddq_marg=5.20
            )


@pytest.mark.parametrize("robot_name", ["kinova_gen3", "franka_panda"])
def test_newton_closed_loop_full_nn_ncbf_under_50pct_mismatch(robot_name: str) -> None:
    base_cfg = load_robot_config(robot_name)
    # 50% parametric mismatch + native joint armature + friction + torque lag
    pf_50 = replace(base_cfg.plant_fidelity, enabled=True, param_mismatch_scale=0.50)
    cfg = replace(base_cfg, plant_fidelity=pf_50)

    backend = NewtonBackend(cfg, device="cpu", substeps=2, realtime_pacing=False, verify_parity=False)
    backend.connect()
    dyn = PinocchioDynamicsModel(cfg.spec)
    ctrl = SafetyCriticalImpedanceController(cfg, dyn, variant="full")

    st0 = backend.prepare()
    ctrl.reset(st0.q, st0.dq)
    seed = ctrl.preview(st0, 0.001).tau_total
    backend.activate(seed)

    # Phase 1: 0.4s TCP push (+15 N) -> compliant motion, min_h >= 0, bounded torque & weights
    backend.trigger_pulse(target="tcp", force_n=15.0, duration_s=0.4)
    min_h_seen = 1e9
    max_tau_ratio = 0.0
    ctrl_times_us: list[float] = []

    for step in range(800):
        if step == 450:
            # Phase 2: unmeasured body push on mid-arm link driving NN adaptation
            backend.trigger_pulse(target="body", force_n=15.0, duration_s=0.25)
        st = backend.read_state()
        cmd = ctrl.step(st, 0.001)
        backend.send_torque(cmd, st, 0.001)
        min_h_seen = min(min_h_seen, cmd.diagnostics.min_h)
        max_tau_ratio = max(max_tau_ratio, float(np.max(np.abs(cmd.tau_total) / cfg.spec.tau_lim)))
        ctrl_times_us.append(cmd.diagnostics.ctrl_time_us)

    p99_us = float(np.percentile(ctrl_times_us, 99))
    assert min_h_seen >= 0.0, f"{robot_name}: NCBF violated (min_h={min_h_seen:.4f})"
    assert max_tau_ratio <= 1.05, f"{robot_name}: torque exceeded tau_lim (ratio={max_tau_ratio:.3f})"
    assert ctrl.nn.frobenius_norm < 77.0 * np.sqrt(7)
    assert np.all(np.isfinite(backend.read_state().q))
    assert p99_us < 1000.0, f"{robot_name}: p99 controller step {p99_us:.1f} us >= 1000 us 1 kHz budget"


def test_legacy_dc_reproduces_rotor_inertia_instability_while_full_is_stable() -> None:
    cfg = load_robot_config("kinova_gen3")
    dyn = PinocchioDynamicsModel(cfg.spec)

    def run_case(enable_dc: bool) -> tuple[float, float, float]:
        backend = NewtonBackend(cfg, device="cpu", substeps=2, realtime_pacing=False, verify_parity=False)
        backend.connect()
        ctrl = SafetyCriticalImpedanceController(
            cfg,
            dyn,
            variant="full",
            enable_legacy_dc=enable_dc,
            alpha_c_legacy=35.0,
            nominal_armature=np.zeros(cfg.spec.ndof, dtype=np.float64),
        )
        st0 = backend.prepare()
        ctrl.reset(st0.q, st0.dq)
        # Small 3 cm target step excites wrist & shoulder eigenmodes under reflected armature
        ee0 = dyn.compute(st0.q, st0.dq).ee_pos
        ctrl.set_target(ee0 + np.array([0.03, -0.02, 0.02]))
        seed = ctrl.preview(st0, 0.001).tau_total
        backend.activate(seed)

        max_dc = 0.0
        max_tau = 0.0
        min_h = 1e9
        for _ in range(1500):
            st = backend.read_state()
            cmd = ctrl.step(st, 0.001)
            backend.send_torque(cmd, st, 0.001)
            max_dc = max(max_dc, float(np.max(np.abs(ctrl.last_d_hat_c))))
            max_tau = max(max_tau, float(np.max(np.abs(cmd.tau_total))))
            min_h = min(min_h, cmd.diagnostics.min_h)
        return max_dc, max_tau, min_h

    dc_legacy, tau_legacy, _ = run_case(enable_dc=True)
    dc_full, tau_full, min_h_full = run_case(enable_dc=False)

    # Legacy d_c blows up violently under reflected rotor inertia; full (d_c = 0) stays calm & safe
    assert dc_legacy > 40.0, f"Expected legacy d_c blow-up under rotor armature, got max|d_c|={dc_legacy:.2f}"
    assert dc_full == 0.0
    assert min_h_full >= 0.0
    assert tau_full <= float(np.max(cfg.spec.tau_lim)) + 1.0


def test_all_seven_variants_step_cleanly() -> None:
    cfg = load_robot_config("kinova_gen3")
    dyn = PinocchioDynamicsModel(cfg.spec)
    backend = NewtonBackend(cfg, device="cpu", substeps=2, realtime_pacing=False, verify_parity=False)
    backend.connect()
    for variant in AVAILABLE_VARIANTS:
        st0 = backend.reset()
        ctrl = SafetyCriticalImpedanceController(cfg, dyn, variant=variant)
        ctrl.reset(st0.q, st0.dq)
        cmd = ctrl.step(st0, 0.001)
        assert np.all(np.isfinite(cmd.tau_total)), f"Non-finite torque in variant {variant}"
