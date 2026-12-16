"""Hardware-agnostic safety watchdog, pre-engage/activate gates, and torque backstop."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from scic.types import ControlCommand, RobotSpec, RobotState, wrap_joint_diff


class SafetyFault(RuntimeError):
    """Raised when a hard safety gate or runtime invariant is violated."""


@dataclass(frozen=True)
class WatchdogConfig:
    max_prepare_joint_velocity_rad_s: float = 0.3
    max_prepare_state_age_s: float = 0.5
    max_activation_joint_drift_rad: float = 0.174533
    state_timeout_s: float = 1.0
    wrench_timeout_s: float = 0.1
    require_fresh_wrench: bool = True
    use_measured_wrench: bool = False
    max_dt_s: float = 0.01

    @staticmethod
    def from_control_dict(cfg: dict[str, Any]) -> "WatchdogConfig":
        return WatchdogConfig(
            max_prepare_joint_velocity_rad_s=float(cfg.get("max_prepare_joint_velocity_rad_s", 0.3)),
            max_prepare_state_age_s=float(cfg.get("max_prepare_state_age_s", 0.5)),
            max_activation_joint_drift_rad=float(cfg.get("max_activation_joint_drift_rad", 0.174533)),
            state_timeout_s=float(cfg.get("state_timeout_s", 1.0)),
            wrench_timeout_s=float(cfg.get("wrench_timeout_s", 0.1)),
            require_fresh_wrench=bool(cfg.get("require_fresh_wrench", True)),
            use_measured_wrench=bool(cfg.get("use_measured_wrench", False)),
            max_dt_s=float(cfg.get("max_dt_s", 0.01)),
        )


class SafetyWatchdog:
    """Enforces engage gates, runtime state freshness, E-stop latch, and torque/rate backstops."""

    def __init__(self, spec: RobotSpec, cfg: WatchdogConfig) -> None:
        self.spec = spec
        self.cfg = cfg
        self._estop_latched = False
        self._estop_reason: str | None = None
        self._q_prepare: np.ndarray | None = None
        self._tau_prev: np.ndarray | None = None
        self._rate_backstop_hits = 0
        self._peak_clamp_hits = 0

    @property
    def estop_latched(self) -> bool:
        return self._estop_latched

    @property
    def estop_reason(self) -> str | None:
        return self._estop_reason

    @property
    def rate_backstop_hits(self) -> int:
        return self._rate_backstop_hits

    @property
    def peak_clamp_hits(self) -> int:
        return self._peak_clamp_hits

    def latch_estop(self, reason: str) -> None:
        self._estop_latched = True
        self._estop_reason = reason

    def clear_estop(self) -> None:
        self._estop_latched = False
        self._estop_reason = None

    def reset(self, tau_seed: np.ndarray | None = None) -> None:
        self._q_prepare = None
        self._tau_prev = None if tau_seed is None else np.asarray(tau_seed, dtype=np.float64).copy()
        self._rate_backstop_hits = 0
        self._peak_clamp_hits = 0

    def validate_state(self, state: RobotState, *, check_timeout: bool = True) -> None:
        if self._estop_latched:
            raise SafetyFault(f"E-STOP latched: {self._estop_reason}")
        if not np.all(np.isfinite(state.q)) or not np.all(np.isfinite(state.dq)):
            raise SafetyFault("Non-finite joint state (q or dq)")
        if state.q.shape != (self.spec.ndof,) or state.dq.shape != (self.spec.ndof,):
            raise SafetyFault(f"State dimension mismatch: expected {self.spec.ndof}")
        if check_timeout and state.state_age_s > self.cfg.state_timeout_s:
            raise SafetyFault(
                f"Stale joint state: age={state.state_age_s:.3f}s > {self.cfg.state_timeout_s:.3f}s"
            )
        if self.cfg.use_measured_wrench and self.cfg.require_fresh_wrench:
            if not state.wrench_valid or state.wrench_age_s > self.cfg.wrench_timeout_s:
                raise SafetyFault(
                    f"Required wrench invalid/stale (valid={state.wrench_valid}, "
                    f"age={state.wrench_age_s:.3f}s > {self.cfg.wrench_timeout_s:.3f}s)"
                )

    def check_prepare_gates(
        self,
        state: RobotState,
        barriers: np.ndarray,
        preview_cmd: ControlCommand,
    ) -> np.ndarray:
        """Run all pre-engagement safety checks; returns validated seed torque."""
        self.validate_state(state, check_timeout=False)
        if state.state_age_s > self.cfg.max_prepare_state_age_s:
            raise SafetyFault(
                f"PREPARE rejected: state age {state.state_age_s:.3f}s > "
                f"{self.cfg.max_prepare_state_age_s:.3f}s"
            )
        max_dq = float(np.max(np.abs(state.dq)))
        if max_dq > self.cfg.max_prepare_joint_velocity_rad_s:
            raise SafetyFault(
                f"PREPARE rejected: max|dq|={max_dq:.3f} rad/s > "
                f"{self.cfg.max_prepare_joint_velocity_rad_s:.3f} rad/s"
            )
        min_h = float(np.min(barriers))
        if min_h < 0.0:
            raise SafetyFault(f"PREPARE rejected: robot outside safe set (min_barrier={min_h:.4f} < 0)")
        if not preview_cmd.qp_ok:
            raise SafetyFault("PREPARE rejected: preview QP infeasible")
        if not np.all(np.isfinite(preview_cmd.tau_total)):
            raise SafetyFault("PREPARE rejected: preview torque is non-finite")
        if np.any(np.abs(preview_cmd.tau_total) > self.spec.tau_peak):
            raise SafetyFault("PREPARE rejected: preview torque exceeds tau_peak")

        self._q_prepare = state.q.copy()
        self._tau_prev = preview_cmd.tau_total.copy()
        return self._tau_prev.copy()

    def check_activate_gates(self, state: RobotState) -> None:
        """Verify shortest-arc joint drift since PREPARE before entering ACTIVE."""
        self.validate_state(state, check_timeout=True)
        if self._q_prepare is None:
            raise SafetyFault("ACTIVATE rejected: prepare() has not succeeded")
        drift = wrap_joint_diff(state.q, self._q_prepare, self.spec.continuous_joint_mask)
        max_drift = float(np.max(np.abs(drift)))
        if max_drift > self.cfg.max_activation_joint_drift_rad:
            raise SafetyFault(
                f"ACTIVATE rejected: joint drift {max_drift:.4f} rad > "
                f"{self.cfg.max_activation_joint_drift_rad:.4f} rad"
            )

    def filter_command(self, cmd: ControlCommand, dt: float) -> np.ndarray:
        """Hard backstop on torque finiteness, tau_peak, and tau_rate_max."""
        if self._estop_latched:
            raise SafetyFault(f"E-STOP latched: {self._estop_reason}")
        tau = np.asarray(cmd.tau_total, dtype=np.float64).copy()
        if tau.shape != (self.spec.ndof,) or not np.all(np.isfinite(tau)):
            raise SafetyFault("Non-finite torque command from controller")

        # Hard datasheet peak clamp
        clipped_peak = np.clip(tau, -self.spec.tau_peak, self.spec.tau_peak)
        if not np.allclose(clipped_peak, tau, atol=1.0e-12):
            self._peak_clamp_hits += 1
        tau = clipped_peak

        # Rate-limit emergency backstop (nominal rate limiting happens INSIDE QP)
        if self._tau_prev is not None and dt > 0.0:
            max_delta = self.spec.tau_rate_max * dt
            lo = self._tau_prev - max_delta
            hi = self._tau_prev + max_delta
            clipped_rate = np.clip(tau, lo, hi)
            if not np.allclose(clipped_rate, tau, atol=1.0e-9):
                self._rate_backstop_hits += 1
            tau = clipped_rate

        self._tau_prev = tau.copy()
        return tau
