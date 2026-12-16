"""Verified Safety-Critical Neural-Network Adaptive Impedance Controller (NN-NCBF-QP).

Implements CONTROLLER_SPEC_NN_NCBF.md 1-to-1 behind ControllerProtocol for both
Kinova Gen3 7-DoF and Franka Emika Panda 7-DoF across Newton sim and real hardware.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from scic.control.nn_approximator import ShlNeuralNetwork, ShlNnConfig
from scic.control.qp_solver import ExactPenaltyQpSolver, compute_admissible_wrench_margin
from scic.dynamics.pinocchio_model import PinocchioDynamicsModel, orientation_error_axis_angle
from scic.types import (
    AVAILABLE_VARIANTS,
    ControlCommand,
    ControllerDiagnostics,
    RobotConfig,
    RobotSpec,
    RobotState,
    wrap_joint_diff,
)

POLYCARPOU_KAPPA = 0.2784645427610738


def _quat_xyzw_to_rot(q: np.ndarray) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1.0e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def compute_k_l(power_l: int) -> float:
    """Exact 4-quadrant MFCQ constant K(l) = ((l-1)/(2l-1))^((l-1)/l) * l/(2l-1)."""
    lf = float(power_l)
    return (((lf - 1.0) / (2.0 * lf - 1.0)) ** ((lf - 1.0) / lf)) * (lf / (2.0 * lf - 1.0))


def validate_mfcq_feasibility(
    spec: RobotSpec,
    *,
    power_l: int,
    gamma_v: float,
    gamma_p: float,
    alpha_o: float,
    ddq_marg: float,
    dt_nom: float = 0.001,
) -> dict[str, float]:
    """Verify all 4 startup feasibility & 4-quadrant MFCQ inequalities from spec section 3."""
    if power_l < 2 or power_l % 2 != 0:
        raise ValueError(f"power_l must be an even integer >= 2, got {power_l}")
    if alpha_o <= 0.0 or alpha_o * dt_nom >= 1.0:
        raise ValueError(f"Observer stability requires 0 < alpha_o * dt < 1 (got {alpha_o * dt_nom:.4f})")
    if not (0.0 < gamma_v * dt_nom <= 1.0 and 0.0 < gamma_p * dt_nom <= 1.0):
        raise ValueError("ZOH stability requires 0 < gamma_v*dt <= 1 and 0 < gamma_p*dt <= 1")

    k_l = compute_k_l(power_l)
    min_vel_clearance = math.inf
    min_q13_clearance = math.inf
    min_q24_clearance = math.inf

    for i in range(spec.ndof):
        vmax = float(spec.dq_max[i])
        if spec.pos_limited_mask[i]:
            q_half = float(spec.q_half[i])
            term_q24 = power_l * (vmax * vmax) / q_half
            q13_clear = gamma_p * vmax - (2.0 * ddq_marg + term_q24 * k_l)
            q24_clear = term_q24 - 2.0 * ddq_marg
            if q13_clear <= 0.0:
                raise ValueError(
                    f"Joint {i + 1} ({spec.joint_names[i]}) violates Q1/Q3 MFCQ: "
                    f"gamma_p*dq_max={gamma_p * vmax:.2f} <= {2.0 * ddq_marg + term_q24 * k_l:.2f}"
                )
            if q24_clear <= 0.0:
                raise ValueError(
                    f"Joint {i + 1} ({spec.joint_names[i]}) violates Q2/Q4 MFCQ: "
                    f"l*dq_max^2/q_half={term_q24:.2f} <= 2*ddq_marg={2.0 * ddq_marg:.2f}"
                )
            min_q13_clearance = min(min_q13_clearance, q13_clear)
            min_q24_clearance = min(min_q24_clearance, q24_clear)
        else:
            vel_clear = gamma_v * vmax - ddq_marg
            if vel_clear <= 0.0:
                raise ValueError(
                    f"Joint {i + 1} ({spec.joint_names[i]}) violates VEL MFCQ: "
                    f"gamma_v*dq_max={gamma_v * vmax:.2f} <= ddq_marg={ddq_marg:.2f}"
                )
            min_vel_clearance = min(min_vel_clearance, vel_clear)

    return {
        "k_l": k_l,
        "min_vel_clearance": min_vel_clearance,
        "min_q13_clearance": min_q13_clearance,
        "min_q24_clearance": min_q24_clearance,
    }


class SafetyCriticalImpedanceController:
    """Verified NN-NCBF-QP adaptive impedance controller (ControllerProtocol)."""

    def __init__(
        self,
        config: RobotConfig,
        dynamics: PinocchioDynamicsModel,
        variant: str | None = None,
        *,
        enable_legacy_dc: bool = False,
        alpha_c_legacy: float = 35.0,
        compute_f_max: bool = False,
        nominal_armature: np.ndarray | None = None,
    ) -> None:
        self.config = config
        self.spec = config.spec
        self.dynamics = dynamics
        self.ndof = self.spec.ndof
        self.enable_legacy_dc = bool(enable_legacy_dc)
        self.alpha_c_legacy = float(alpha_c_legacy)
        self.compute_f_max = bool(compute_f_max)
        self._compute_f_max_now = True
        if nominal_armature is None:
            cfg_arm = config.control.get("nominal_armature")
            self._nominal_armature = (
                np.zeros(self.ndof, dtype=np.float64)
                if cfg_arm is None
                else np.asarray(cfg_arm, dtype=np.float64).reshape(self.ndof)
            )
        else:
            self._nominal_armature = np.asarray(nominal_armature, dtype=np.float64).reshape(self.ndof)
        self._has_nominal_armature = bool(np.any(self._nominal_armature > 0.0))
        self._nominal_armature_diag = np.diag(self._nominal_armature)

        self._variant = variant or str(config.control.get("default_variant", "full"))
        if self._variant not in AVAILABLE_VARIANTS:
            raise ValueError(f"Unknown variant '{self._variant}'. Available: {AVAILABLE_VARIANTS}")

        ctrl = config.control
        imp = ctrl.get("impedance", {})
        self._md_diag = np.asarray(imp.get("mass", [1.0] * 6), dtype=np.float64)
        self._kd_diag = np.asarray(imp.get("stiffness", [1200, 1200, 1200, 25, 25, 25]), dtype=np.float64)
        self._bd_diag = np.asarray(imp.get("damping", [69.2820323, 69.2820323, 69.2820323, 10, 10, 10]), dtype=np.float64)

        mapping = ctrl.get("mapping", {})
        self._dls_alpha = float(mapping.get("dls_alpha", 50.0))
        self._dls_kmax = float(mapping.get("dls_kmax", 0.025))
        self._sing_sigma_min = float(mapping.get("singular_sigma_min", 0.01))
        self._sing_sigma_max = float(mapping.get("singular_sigma_max", 0.03))
        self._k_damp = float(mapping.get("nullspace_damping", 50.0))

        ref = ctrl.get("reference", {})
        self._lam = np.asarray(ref.get("lambda", [20.0] * self.ndof), dtype=np.float64)
        self._kr = np.asarray(ref.get("kr", [20.0] * self.ndof), dtype=np.float64)
        self._kv = self._lam + self._kr
        self._kp = self._kr * self._lam

        nn_cfg = ctrl.get("nn", {})
        gamma_w_vec = np.asarray(nn_cfg.get("gamma_w", [4.0, 4.0, 4.0, 4.0, 6.0, 6.0, 6.0]), dtype=np.float64)
        self.nn = ShlNeuralNetwork(
            ShlNnConfig(
                ndof=self.ndof,
                num_neurons=int(nn_cfg.get("num_neurons", 64)),
                gamma_w=gamma_w_vec,
                sigma_w=float(nn_cfg.get("sigma_w", 0.02)),
                theta_bound=float(nn_cfg.get("theta_bound", 75.0)),
                eps_theta=float(nn_cfg.get("eps_theta", 2.0)),
                c_dq=float(nn_cfg.get("c_dq", 3.0)),
                c_xi=float(nn_cfg.get("c_xi", 20.0)),
                seed=int(nn_cfg.get("seed", 42)),
            )
        )

        smc = ctrl.get("smc", {})
        self._kappa = float(smc.get("kappa", POLYCARPOU_KAPPA))
        self._eps_smc = float(smc.get("epsilon", 0.025))
        self._gamma_w_smc = float(smc.get("gamma_w", 0.80))
        self._sigma_w_smc = float(smc.get("sigma_w", 0.0125))

        obs = ctrl.get("observer", {})
        self._alpha_o = float(obs.get("alpha_o", 40.0))
        self._bar_omega_1 = float(obs.get("bar_omega_1", 100.0))
        self._e_o0 = float(obs.get("e_o0", 0.0))
        self._ddq_zoh = float(obs.get("ddq_zoh", 0.20))
        self._ddq_marg = max(self._e_o0, self._bar_omega_1 / self._alpha_o) + self._ddq_zoh

        cbf = ctrl.get("cbf", {})
        self._power_l = int(cbf.get("power_l", 6))
        self._gamma_v = float(cbf.get("gamma_v", 10.0))
        self._gamma_p = float(cbf.get("gamma_p", 10.0))

        dt_nom = 1.0 / float(ctrl.get("loop_hz", 1000.0))
        self.mfcq_report = validate_mfcq_feasibility(
            self.spec,
            power_l=self._power_l,
            gamma_v=self._gamma_v,
            gamma_p=self._gamma_p,
            alpha_o=self._alpha_o,
            ddq_marg=self._ddq_marg,
            dt_nom=dt_nom,
        )

        qp_cfg = ctrl.get("qp", {})
        self.qp = ExactPenaltyQpSolver(
            self.ndof,
            rho=float(qp_cfg.get("exact_penalty", 1000.0)),
            eps_s=float(qp_cfg.get("slack_regularization", 1.0e-6)),
        )

        # Stateful controller vectors
        self._q_imp = self.spec.q_home.copy()
        self._dq_imp = np.zeros(self.ndof, dtype=np.float64)
        self._q_ref = self.spec.q_home.copy()
        self._dq_ref = np.zeros(self.ndof, dtype=np.float64)
        self._w_hat = np.zeros(self.ndof, dtype=np.float64)
        self._ell_o = np.zeros(self.ndof, dtype=np.float64)
        self._ell_c = np.zeros(self.ndof, dtype=np.float64)  # Only used when enable_legacy_dc=True
        self._last_d_hat_c = np.zeros(self.ndof, dtype=np.float64)
        self._last_f_max: float = -1.0
        self._tau_prev: np.ndarray | None = None
        self._tau_fci_prev: np.ndarray | None = None
        self._elapsed_s: float = 0.0

        self._ee_pos_des = np.zeros(3, dtype=np.float64)
        self._ee_rot_des = np.eye(3, dtype=np.float64)
        self.reset(self.spec.q_home, np.zeros(self.ndof, dtype=np.float64))

    @property
    def variant(self) -> str:
        return self._variant

    @property
    def last_d_hat_c(self) -> np.ndarray:
        return self._last_d_hat_c.copy()

    @property
    def last_f_max(self) -> float:
        return float(self._last_f_max)

    @property
    def q_imp(self) -> np.ndarray:
        return self._q_imp.copy()

    def set_variant(self, variant: str) -> None:
        if variant not in AVAILABLE_VARIANTS:
            raise ValueError(f"Unknown variant '{variant}'. Available: {AVAILABLE_VARIANTS}")
        self._variant = variant

    def reset(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        ee_pos_des: np.ndarray | None = None,
        ee_quat_des_xyzw: np.ndarray | None = None,
        tau_prev: np.ndarray | None = None,
    ) -> None:
        q_arr = np.asarray(q, dtype=np.float64).copy()
        dq_arr = np.asarray(dq, dtype=np.float64).copy()
        snap = self.dynamics.compute(q_arr, dq_arr)

        self._q_imp = q_arr.copy()
        self._dq_imp = dq_arr.copy()
        self._q_ref = q_arr.copy()
        self._dq_ref = dq_arr.copy()
        self.nn.reset()
        self._w_hat.fill(0.0)
        self._ell_o = -self._alpha_o * dq_arr
        self._ell_c = -self.alpha_c_legacy * dq_arr
        self._last_d_hat_c.fill(0.0)
        self._tau_prev = None if tau_prev is None else np.asarray(tau_prev, dtype=np.float64).copy()
        self._tau_fci_prev = (
            None
            if self._tau_prev is None
            else (self._tau_prev - snap.gravity)
        )
        self._elapsed_s = 0.0

        self._ee_pos_des = (
            snap.ee_pos.copy()
            if ee_pos_des is None
            else np.asarray(ee_pos_des, dtype=np.float64).reshape(3).copy()
        )
        self._ee_rot_des = (
            snap.ee_rot.copy()
            if ee_quat_des_xyzw is None
            else _quat_xyzw_to_rot(np.asarray(ee_quat_des_xyzw, dtype=np.float64).reshape(4))
        )

    def set_target(
        self,
        ee_pos: np.ndarray,
        ee_quat_xyzw: np.ndarray | None = None,
    ) -> None:
        self._ee_pos_des = np.asarray(ee_pos, dtype=np.float64).reshape(3).copy()
        if ee_quat_xyzw is not None:
            self._ee_rot_des = _quat_xyzw_to_rot(np.asarray(ee_quat_xyzw, dtype=np.float64).reshape(4))

    def _compute_cbf(self, q: np.ndarray, dq: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Unified asymmetric position-velocity NCBF values h(q, dq) and bounds (alpha_A, alpha_B)."""
        h = np.empty(self.ndof, dtype=np.float64)
        alpha_a = np.empty(self.ndof, dtype=np.float64)
        alpha_b = np.empty(self.ndof, dtype=np.float64)
        l = self._power_l
        l_minus_1 = l - 1

        for i in range(self.ndof):
            vmax = float(self.spec.dq_max[i])
            dqi = float(dq[i])
            if self.spec.pos_limited_mask[i]:
                q_mid = float(self.spec.q_mid[i])
                q_half = float(self.spec.q_half[i])
                q_bar = float(q[i]) - q_mid
                u_pos = q_bar / q_half
                r1_q = max(0.0, u_pos)
                r2_q = max(0.0, -u_pos)
                r1_v = max(0.0, dqi / vmax)
                r2_v = max(0.0, -dqi / vmax)
                hp1 = 1.0 - (r1_q ** l) - r1_v
                hp2 = 1.0 - (r2_q ** l) - r2_v
                h[i] = min(hp1, hp2)
                alpha_a[i] = vmax * (-l * (dqi / q_half) * (r2_q ** l_minus_1) - self._gamma_p * hp2)
                alpha_b[i] = vmax * (-l * (dqi / q_half) * (r1_q ** l_minus_1) + self._gamma_p * hp1)
            else:
                hv1 = vmax - dqi
                hv2 = vmax + dqi
                h[i] = min(hv1, hv2)
                alpha_a[i] = -self._gamma_v * hv2
                alpha_b[i] = self._gamma_v * hv1
        return h, alpha_a, alpha_b

    def evaluate_barriers(self, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
        h, _, _ = self._compute_cbf(np.asarray(q, dtype=np.float64), np.asarray(dq, dtype=np.float64))
        return h

    def _impedance_joint_acceleration(self, wrench_tcp: np.ndarray) -> np.ndarray:
        """Adaptive DLS + singularity-consistent projection + nullspace damping (spec section 2.1)."""
        pos_imp, rot_imp, J, J_dot = self.dynamics.tcp_kinematics_and_jdot(self._q_imp, self._dq_imp)
        U, sigma, Vt = np.linalg.svd(J, full_matrices=False)

        # Adaptive DLS inverse
        s_sigma = 2.0 / (1.0 + np.exp(self._dls_alpha * sigma))
        k_q = self._dls_kmax * s_sigma
        inv_diag = sigma / (sigma * sigma + k_q)
        J_inv = (Vt.T * inv_diag[None, :]) @ U.T

        dot_z_imp = J @ self._dq_imp
        pos_err = self._ee_pos_des - pos_imp
        ori_err = orientation_error_axis_angle(self._ee_rot_des, rot_imp)
        z_err = np.concatenate((pos_err, ori_err))
        a_x = (self._bd_diag * (-dot_z_imp) + self._kd_diag * z_err + wrench_tcp) / self._md_diag

        # Singularity-consistent projection
        a_x_consistent = a_x.copy()
        for i in range(sigma.shape[0]):
            si = float(sigma[i])
            if si >= self._sing_sigma_max:
                w_i = 0.0
            elif si <= self._sing_sigma_min:
                w_i = 1.0
            else:
                dist = (si - self._sing_sigma_min) / (self._sing_sigma_max - self._sing_sigma_min)
                w_i = 0.5 * (1.0 + math.cos(math.pi * dist))
            if w_i > 0.0:
                u_i = U[:, i]
                a_x_consistent -= w_i * float(np.dot(u_i, a_x)) * u_i

        null_proj = np.eye(self.ndof) - J_inv @ J
        return J_inv @ (a_x_consistent - J_dot @ self._dq_imp) + null_proj @ (-self._k_damp * self._dq_imp)

    def _variant_flags(self) -> tuple[bool, bool, bool, bool, bool]:
        """Return (use_nn, use_smc, use_dob, use_qp, use_aworm)."""
        v = self._variant
        if v == "full":
            return True, True, True, True, False
        if v == "aworm":
            return True, True, True, True, True
        if v == "smc_cbf_qp":
            return True, True, False, True, False
        if v == "cbf_qp":
            return False, False, False, True, False
        if v == "mr_nn":
            return True, False, False, False, False
        # nominal or gravity_comp
        return False, False, False, False, False

    def _compute_step(self, state: RobotState, dt: float, *, commit: bool) -> ControlCommand:
        t0 = time.perf_counter()
        q = np.asarray(state.q, dtype=np.float64)
        dq = np.asarray(state.dq, dtype=np.float64)
        wrench_tcp = np.asarray(state.wrench_tcp_base, dtype=np.float64).reshape(6)

        snap = self.dynamics.compute(q, dq)
        m_hat = snap.mass_matrix + self._nominal_armature_diag if self._has_nominal_armature else snap.mass_matrix
        tau_h = snap.jacobian_tcp.T @ wrench_tcp
        barriers, alpha_a, alpha_b = self._compute_cbf(q, dq)

        e_pos_act = self._ee_pos_des - snap.ee_pos
        e_ori_act = orientation_error_axis_angle(self._ee_rot_des, snap.ee_rot)

        if self._variant == "gravity_comp":
            tau_cmd = snap.gravity.copy()
            if commit:
                self._tau_prev = tau_cmd.copy()
            ctrl_time_us = (time.perf_counter() - t0) * 1.0e6
            diag = ControllerDiagnostics(
                q_ref=q.copy(),
                ee_pos=snap.ee_pos.copy(),
                ee_des=self._ee_pos_des.copy(),
                ee_pos_err_m=float(np.linalg.norm(e_pos_act)),
                ee_ori_err_rad=float(np.linalg.norm(e_ori_act)),
                min_h=float(np.min(barriers)),
                barrier=barriers,
                max_abs_r=0.0,
                nn_weight_norm=0.0,
                max_ddq_diff=0.0,
                max_torque_slack=0.0,
                qp_time_us=0.0,
                ctrl_time_us=ctrl_time_us,
                max_abs_tau=float(np.max(np.abs(tau_cmd))),
                tcp_force_n=float(np.linalg.norm(wrench_tcp[:3])),
                max_abs_ah=0.0,
                max_w_hat=0.0,
                max_abs_do=0.0,
                max_robust_margin=0.0,
                cbf_active_mask=[False] * self.ndof,
                cbf_active_count=0,
                qp_bypassed=True,
                qp_status="bypass",
                cbf_lower=alpha_a,
                cbf_upper=alpha_b,
            )
            return ControlCommand(tau_total=tau_cmd, qp_ok=True, diagnostics=diag)

        use_nn, use_smc, use_dob, use_qp, use_aworm = self._variant_flags()

        # 1. Virtual impedance acceleration & nominal command
        ddq_imp = self._impedance_joint_acceleration(wrench_tcp)
        e_imp = wrap_joint_diff(self._q_imp, q, self.spec.continuous_joint_mask)
        de_imp = self._dq_imp - dq
        ddq_nom = ddq_imp + self._kv * de_imp + self._kp * e_imp

        # 2. Command-driven reference-model errors (or impedance error for AWORM)
        e_ref = wrap_joint_diff(self._q_ref, q, self.spec.continuous_joint_mask)
        de_ref = self._dq_ref - dq
        r_ref = de_ref + self._lam * e_ref
        r_imp = de_imp + self._lam * e_imp
        r_learn = r_imp if use_aworm else r_ref

        # 3. Smooth SMC (driven by r_ref) & self-damped safety DOB with time-varying margin
        if use_smc:
            ddq_s = self._w_hat * np.tanh((self._kappa / self._eps_smc) * r_ref * self._w_hat)
        else:
            ddq_s = np.zeros(self.ndof, dtype=np.float64)

        if use_dob:
            d_hat_o = self._ell_o + self._alpha_o * dq
            exp_decay = math.exp(-self._alpha_o * max(0.0, self._elapsed_s))
            ss_bound = self._bar_omega_1 / self._alpha_o
            m_o_t = max(ss_bound, self._e_o0 * exp_decay + ss_bound * (1.0 - exp_decay))
            margin = m_o_t + self._ddq_zoh
        else:
            d_hat_o = np.zeros(self.ndof, dtype=np.float64)
            margin = 0.0

        # Optional diagnostic-only legacy d_c reproduction (disabled in all normal modes!)
        d_hat_c = (
            self._ell_c + self.alpha_c_legacy * dq
            if self.enable_legacy_dc
            else np.zeros(self.ndof, dtype=np.float64)
        )
        self._last_d_hat_c = d_hat_c.copy()

        # 4. Robust asymmetric NCBF acceleration box
        ddq_lo = alpha_a - ddq_s - d_hat_o + margin
        ddq_hi = alpha_b - ddq_s - d_hat_o - margin

        # 5. Pre-QP SHL-NN evaluation (xi_bar = -Kv*de - Kp*e; legacy d_c uses ddq_s - d_hat_c)
        if use_nn:
            xi_bar = (ddq_s - d_hat_c) if self.enable_legacy_dc else (-self._kv * de_ref - self._kp * e_ref)
            f_hat, phi = self.nn.predict(q, dq, xi_bar)
        else:
            f_hat = np.zeros(self.ndof, dtype=np.float64)
            phi = np.zeros(self.nn.num_neurons, dtype=np.float64)

        # 6. Base torque & rate-tightened effective torque bounds
        robustness = ddq_s - d_hat_c - f_hat
        tau_base = tau_h - snap.coriolis_bias - snap.gravity - m_hat @ robustness

        tau_lo_eff = -self.spec.tau_lim
        tau_hi_eff = self.spec.tau_lim
        if self._tau_prev is not None and dt > 0.0:
            delta_max = self.spec.tau_rate_max * dt
            if self.spec.compensates_gravity_internally and self._tau_fci_prev is not None:
                # Franka FCI enforces 1000 Nm/s on gravity-subtracted tau_d = tau_total - g(q)
                tau_fci_lo = self._tau_fci_prev - delta_max
                tau_fci_hi = self._tau_fci_prev + delta_max
                tau_lo_eff = np.maximum(tau_lo_eff, snap.gravity + tau_fci_lo)
                tau_hi_eff = np.minimum(tau_hi_eff, snap.gravity + tau_fci_hi)
            else:
                tau_lo_eff = np.maximum(tau_lo_eff, self._tau_prev - delta_max)
                tau_hi_eff = np.minimum(tau_hi_eff, self._tau_prev + delta_max)
            # Keep rate box nonempty if gravity shifted abruptly
            inv_rate = tau_lo_eff > tau_hi_eff
            if np.any(inv_rate):
                mid_t = np.clip(0.5 * (tau_lo_eff + tau_hi_eff), -self.spec.tau_lim, self.spec.tau_lim)
                tau_lo_eff = np.where(inv_rate, mid_t, tau_lo_eff)
                tau_hi_eff = np.where(inv_rate, mid_t, tau_hi_eff)

        # 7. Exact-penalty NCBF-QP (or direct nominal pass-through for nominal/mr_nn)
        if use_qp:
            qp_res = self.qp.solve(
                ddq_nom=ddq_nom,
                ddq_lo=ddq_lo,
                ddq_hi=ddq_hi,
                mass_matrix=m_hat,
                tau_base=tau_base,
                tau_lo_eff=tau_lo_eff,
                tau_hi_eff=tau_hi_eff,
                tau_scale=self.spec.tau_lim,
            )
            ddq_cmd = qp_res.ddq_cmd
            slack = qp_res.slack
            qp_ok = qp_res.qp_ok
            qp_bypassed = qp_res.bypassed
            qp_status = qp_res.status
            qp_time_us = qp_res.solve_time_us
        else:
            ddq_cmd = ddq_nom.copy()
            slack = np.zeros(self.ndof, dtype=np.float64)
            qp_ok = True
            qp_bypassed = True
            qp_status = "bypass"
            qp_time_us = 0.0

        tau_cmd = m_hat @ ddq_cmd - tau_base

        if self.compute_f_max and self._compute_f_max_now:
            f_vec = wrench_tcp[:3]
            f_dir = f_vec if float(np.linalg.norm(f_vec)) > 1.0e-6 else None
            self._last_f_max = compute_admissible_wrench_margin(
                jacobian_tcp=snap.jacobian_tcp,
                mass_matrix=m_hat,
                c_plus_g_plus_rob=snap.coriolis_bias + snap.gravity + m_hat @ robustness,
                ddq_lo=ddq_lo,
                ddq_hi=ddq_hi,
                tau_lim=self.spec.tau_lim,
                tau_lo_eff=tau_lo_eff,
                tau_hi_eff=tau_hi_eff,
                force_direction=f_dir,
            )

        # 8. Advance internal states (explicit forward Euler, spec section 4 step 9-10)
        if commit and dt > 0.0:
            ddq_ref = ddq_cmd - self._kv * de_ref - self._kp * e_ref

            self._q_imp = self._q_imp + dt * self._dq_imp
            self._dq_imp = self._dq_imp + dt * ddq_imp
            self._q_ref = self._q_ref + dt * self._dq_ref
            self._dq_ref = self._dq_ref + dt * ddq_ref

            if use_nn:
                self.nn.step_update(phi, r_learn, dt)
            if use_smc:
                w_dot = self._gamma_w_smc * (np.abs(r_learn) - self._sigma_w_smc * self._w_hat)
                self._w_hat = np.maximum(0.0, self._w_hat + dt * w_dot)
            if use_dob:
                ell_o_dot = -self._alpha_o * (ddq_cmd + ddq_s + d_hat_o)
                self._ell_o = self._ell_o + dt * ell_o_dot
            if self.enable_legacy_dc:
                # Exact pre-removal 1ba049a equation: ell_c_dot = -alpha_c * (ddq_cmd + ddq_s)
                ell_c_dot = -self.alpha_c_legacy * (ddq_cmd + ddq_s)
                self._ell_c = self._ell_c + dt * ell_c_dot

            self._tau_prev = tau_cmd.copy()
            self._tau_fci_prev = (tau_cmd - snap.gravity).copy()
            self._elapsed_s += dt

        ctrl_time_us = (time.perf_counter() - t0) * 1.0e6
        ddq_diff = np.abs(ddq_nom - ddq_cmd)
        cbf_active = [bool(ddq_diff[j] > 1.0e-3 or slack[j] > 1.0e-3) for j in range(self.ndof)]

        diag = ControllerDiagnostics(
            q_ref=self._q_ref.copy(),
            ee_pos=snap.ee_pos.copy(),
            ee_des=self._ee_pos_des.copy(),
            ee_pos_err_m=float(np.linalg.norm(e_pos_act)),
            ee_ori_err_rad=float(np.linalg.norm(e_ori_act)),
            min_h=float(np.min(barriers)),
            barrier=barriers,
            max_abs_r=float(np.max(np.abs(r_learn))),
            nn_weight_norm=self.nn.frobenius_norm if use_nn else 0.0,
            max_ddq_diff=float(np.max(ddq_diff)),
            max_torque_slack=float(np.max(slack)),
            qp_time_us=qp_time_us,
            ctrl_time_us=ctrl_time_us,
            max_abs_tau=float(np.max(np.abs(tau_cmd))),
            tcp_force_n=float(np.linalg.norm(wrench_tcp[:3])),
            max_abs_ah=float(np.max(np.abs(ddq_s))),
            max_w_hat=float(np.max(self._w_hat)) if use_smc else 0.0,
            max_abs_do=float(np.max(np.abs(d_hat_o))),
            max_robust_margin=float(margin),
            cbf_active_mask=cbf_active,
            cbf_active_count=sum(cbf_active),
            qp_bypassed=qp_bypassed,
            qp_status=qp_status,
            d_hat_o=d_hat_o,
            f_hat=f_hat,
            qp_slack=slack,
            cbf_lower=ddq_lo,
            cbf_upper=ddq_hi,
        )
        return ControlCommand(tau_total=tau_cmd, qp_ok=qp_ok, diagnostics=diag)

    def preview(self, state: RobotState, dt: float) -> ControlCommand:
        return self._compute_step(state, dt, commit=False)

    def step(self, state: RobotState, dt: float) -> ControlCommand:
        return self._compute_step(state, dt, commit=True)
