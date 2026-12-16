"""Franka Emika Panda / FR3 1 kHz FCI hardware backend (callback-driven libfranka / panda-py)."""

from __future__ import annotations

import gc
import threading
import time
from typing import Any

import numpy as np

from scic.hal.base import RobotBackend, StepCallback
from scic.types import ControlCommand, RobotConfig, RobotState


class FrankaBackend(RobotBackend):
    """Callback-driven 1 kHz Franka FCI backend (supports panda-py / pylibfranka).

    Key hardware invariants handled strictly at this HAL boundary:
    1. FCI adds internal gravity compensation to franka::Torques, so send_torque()
       subtracts libfranka's own model.gravity(state) (never URDF g_hat).
    2. FCI's 1000 Nm/s torque-rate cap is enforced inside the controller QP via
       spec.tau_rate_max, with SafetyWatchdog acting as hard emergency backstop.
    3. O_F_ext_hat_K (joint-torque external wrench observer) is disabled by default
       (use_measured_wrench=False) unless explicitly calibrated & enabled.
    4. safe_stop() signals the FCI callback to return MotionFinished(Torques(0)),
       which cleanly holds gravity and engages brakes without dropping the arm.
    """

    def __init__(
        self,
        config: RobotConfig,
        *,
        robot_ip: str | None = None,
        use_measured_wrench: bool | None = None,
        compute_only: bool = False,
    ) -> None:
        super().__init__(config, compute_only=compute_only)
        hw = config.hardware
        self.robot_ip = robot_ip or str(hw.get("ip_address", "172.16.0.2"))
        self.wrench_sign = float(hw.get("wrench_sign", 1.0))
        self.use_measured_wrench = (
            bool(config.control.get("use_measured_wrench", False))
            if use_measured_wrench is None
            else bool(use_measured_wrench)
        )
        self._panda: Any = None
        self._model: Any = None
        self._driver: str = "none"
        self._stop_requested = threading.Event()
        self._last_state: RobotState | None = None
        self._last_tau_fci = np.zeros(self.spec.ndof, dtype=np.float64)

    @property
    def mode(self) -> str:
        return "panda"

    def connect(self) -> None:
        try:
            import pylibfranka

            self._panda = pylibfranka.Robot(self.robot_ip)
            self._model = self._panda.load_model()
            self._driver = "pylibfranka"
            return
        except ImportError:
            pass

        try:
            import panda_py

            self._panda = panda_py.Panda(self.robot_ip)
            self._model = self._panda.get_model()
            self._driver = "panda_py"
            return
        except ImportError as exc:
            raise RuntimeError(
                "FrankaBackend requires 'pylibfranka' or 'panda-py' (with PREEMPT_RT kernel). "
                "Use docker/Dockerfile.panda or install libfranka Python bindings."
            ) from exc

    def _state_from_fci(self, fci_state: Any, t_s: float) -> RobotState:
        q = np.asarray(fci_state.q, dtype=np.float64).reshape(self.spec.ndof)
        dq = np.asarray(fci_state.dq, dtype=np.float64).reshape(self.spec.ndof)
        tau_j = np.asarray(fci_state.tau_J, dtype=np.float64).reshape(self.spec.ndof)
        g_fci = np.asarray(self._model.gravity(fci_state), dtype=np.float64).reshape(self.spec.ndof)

        if self.use_measured_wrench and hasattr(fci_state, "O_F_ext_hat_K"):
            wrench = self.wrench_sign * np.asarray(fci_state.O_F_ext_hat_K, dtype=np.float64).reshape(6)
        else:
            wrench = np.zeros(6, dtype=np.float64)

        return RobotState(
            t_s=t_s,
            q=q,
            dq=dq,
            tau_measured=tau_j,
            wrench_tcp_base=wrench,
            wrench_valid=True,
            state_age_s=0.0,
            wrench_age_s=0.0,
            gravity_hw=g_fci,
        )

    def prepare(self) -> RobotState:
        if self._panda is None:
            raise RuntimeError("FrankaBackend not connected")
        raw = self._panda.read_once() if self._driver == "pylibfranka" else self._panda.get_state()
        self._last_state = self._state_from_fci(raw, time.monotonic())
        self._stop_requested.clear()
        return self._last_state

    def activate(self, seed_torque: np.ndarray) -> RobotState:
        if self._last_state is None:
            return self.prepare()
        return self._last_state

    def read_state(self) -> RobotState:
        if self._panda is None:
            raise RuntimeError("FrankaBackend not connected")
        raw = self._panda.read_once() if self._driver == "pylibfranka" else self._panda.get_state()
        self._last_state = self._state_from_fci(raw, time.monotonic())
        return self._last_state

    def compute_fci_torque(self, tau_total: np.ndarray, state: RobotState) -> np.ndarray:
        """Subtract libfranka's internal model.gravity(state) from controller's total torque."""
        if state.gravity_hw is None:
            raise RuntimeError("Franka state missing libfranka model.gravity(state) vector")
        return np.asarray(tau_total, dtype=np.float64) - state.gravity_hw

    def send_torque(self, cmd: ControlCommand, state: RobotState, dt: float) -> np.ndarray:
        tau_fci = self.compute_fci_torque(cmd.tau_total, state)
        self._last_tau_fci = np.zeros(self.spec.ndof, dtype=np.float64) if self.compute_only else tau_fci
        return self._last_tau_fci.copy()

    def safe_stop(self, reason: str) -> None:
        # Triggers MotionFinished(Torques(0)) on the very next 1 kHz FCI callback tick
        self._stop_requested.set()

    def run_control_loop(
        self,
        step_fn: StepCallback,
        stop_event: threading.Event,
    ) -> None:
        if self._panda is None:
            raise RuntimeError("FrankaBackend not connected")
        self._stop_requested.clear()

        if self.compute_only:
            # Dry-run: read state at 1 kHz without commanding FCI torque mode
            while not stop_event.is_set() and not self._stop_requested.is_set():
                t0 = time.monotonic()
                state = self.read_state()
                _, keep_running = step_fn(state, 0.001)
                if not keep_running:
                    break
                dt_rem = 0.001 - (time.monotonic() - t0)
                if dt_rem > 0.0:
                    time.sleep(dt_rem)
            return

        # Disable Python cyclic GC inside real-time 1 kHz FCI callback thread
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            if self._driver == "pylibfranka":
                import pylibfranka

                def fci_callback(fci_state: Any, duration: Any) -> Any:
                    dt = max(1.0e-4, float(duration.to_sec())) if hasattr(duration, "to_sec") else 0.001
                    if stop_event.is_set() or self._stop_requested.is_set():
                        return pylibfranka.MotionFinished(pylibfranka.Torques([0.0] * self.spec.ndof))
                    state = self._state_from_fci(fci_state, time.monotonic())
                    cmd, keep_running = step_fn(state, dt)
                    if not keep_running or self._stop_requested.is_set():
                        return pylibfranka.MotionFinished(pylibfranka.Torques([0.0] * self.spec.ndof))
                    tau_fci = self.compute_fci_torque(cmd.tau_total, state)
                    return pylibfranka.Torques(tau_fci.tolist())

                self._panda.control(fci_callback)
            else:
                # panda-py 1 kHz torque controller callback
                with self._panda.create_context(frequency=1000.0) as ctx:
                    while ctx.ok() and not stop_event.is_set() and not self._stop_requested.is_set():
                        state = self._state_from_fci(self._panda.get_state(), time.monotonic())
                        cmd, keep_running = step_fn(state, 0.001)
                        if not keep_running or self._stop_requested.is_set():
                            break
                        tau_fci = self.compute_fci_torque(cmd.tau_total, state)
                        self._panda.send_torque(tau_fci)
        finally:
            if gc_was_enabled:
                gc.enable()
