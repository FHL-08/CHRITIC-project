"""Unified 1 kHz control runner orchestrating HAL, ControllerCore, Watchdog, Logger, and Telemetry."""

from __future__ import annotations

from pathlib import Path
import math
import threading
import time
from typing import Any, Callable

import numpy as np

from scic.control.core import SafetyCriticalImpedanceController
from scic.control.watchdog import SafetyFault, SafetyWatchdog, WatchdogConfig
from scic.dynamics.pinocchio_model import PinocchioDynamicsModel
from scic.hal.base import RobotBackend
from scic.hal.newton_backend import NewtonBackend
from scic.runtime.logger import ExperimentLogger
from scic.types import (
    AVAILABLE_ROBOTS,
    AVAILABLE_VARIANTS,
    ControlCommand,
    ControllerDiagnostics,
    ControllerProtocol,
    PLATFORM_ROOT,
    RobotConfig,
    RobotState,
    RunnerState,
    TelemetryFrame,
    load_robot_config,
    normalize_robot_name,
)

ControllerFactory = Callable[[RobotConfig, PinocchioDynamicsModel, str], ControllerProtocol]


def default_controller_factory(
    config: RobotConfig,
    dynamics: PinocchioDynamicsModel,
    variant: str,
) -> ControllerProtocol:
    """Instantiate the verified NN-NCBF-QP SafetyCriticalImpedanceController."""
    return SafetyCriticalImpedanceController(config, dynamics, variant=variant)


class ControlRunner:
    """Runs the exact same controller + watchdog loop over Newton sim or real hardware."""

    def __init__(
        self,
        backend: RobotBackend,
        *,
        variant: str | None = None,
        controller_factory: ControllerFactory = default_controller_factory,
        recordings_dir: Path | None = None,
        telemetry_hz: float = 30.0,
    ) -> None:
        self.backend = backend
        self.config = backend.config
        self.spec = backend.spec
        self._controller_factory = controller_factory
        self._recordings_dir = recordings_dir or (PLATFORM_ROOT / "data" / "recordings")
        self._telemetry_period = 1.0 / max(1.0, float(telemetry_hz))

        self.dynamics = PinocchioDynamicsModel(self.spec)
        initial_variant = variant or str(self.config.control.get("default_variant", "full"))
        self.controller: ControllerProtocol = controller_factory(self.config, self.dynamics, initial_variant)
        self.watchdog = SafetyWatchdog(self.spec, WatchdogConfig.from_control_dict(self.config.control))

        self._lock = threading.RLock()
        self._fsm_state = RunnerState.IDLE
        self._fault_reason: str | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._logger: ExperimentLogger | None = None
        self._last_telemetry_mono: float = 0.0
        self._latest_frame: TelemetryFrame | None = None
        self._target_smoothing_tau_s: float = max(
            0.0, float(self.config.control.get("target_smoothing_tau_s", 0.05))
        )
        self._target_pos_goal: np.ndarray | None = None
        self._target_pos_filtered: np.ndarray | None = None
        self._target_quat_goal: np.ndarray | None = None

    @property
    def fsm_state(self) -> RunnerState:
        with self._lock:
            return self._fsm_state

    @property
    def fault_reason(self) -> str | None:
        with self._lock:
            return self._fault_reason

    def get_info(self) -> dict[str, Any]:
        with self._lock:
            return {
                "robot": self.spec.name,
                "mode": self.backend.mode,
                "variant": self.controller.variant,
                "available_variants": list(AVAILABLE_VARIANTS),
                "available_robots": list(AVAILABLE_ROBOTS),
                "spec": self.spec.to_api_dict(),
            }

    def get_latest_frame(self) -> TelemetryFrame | None:
        with self._lock:
            return self._latest_frame

    def start(self) -> None:
        """Connect -> PREPARE gates -> ACTIVATE (with pose recapture) -> launch 1 kHz control thread."""
        with self._lock:
            self._fsm_state = RunnerState.PREPARING
            self._fault_reason = None

        self.backend.connect()
        state = self.backend.prepare()

        dt = 1.0 / float(self.config.control.get("loop_hz", 1000.0))
        self.controller.reset(state.q, state.dq)
        barriers = self.controller.evaluate_barriers(state.q, state.dq)
        preview = self.controller.preview(state, dt)
        seed_torque = self.watchdog.check_prepare_gates(state, barriers, preview)

        with self._lock:
            self._fsm_state = RunnerState.ENGAGING
        live_state = self.backend.activate(seed_torque)

        self.watchdog.check_activate_gates(live_state)
        if bool(self.config.control.get("recapture_current_pose_on_activate", True)):
            self.controller.reset(live_state.q, live_state.dq, tau_prev=seed_torque)

        with self._lock:
            self._target_pos_goal = None
            self._target_pos_filtered = self.dynamics.compute(live_state.q, live_state.dq).ee_pos.copy()
            self._target_quat_goal = None
            self._fsm_state = RunnerState.ACTIVE
            self._publish_snapshot(live_state, preview, force=True)

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="scic-control", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._stop_recording()
        self.backend.safe_stop("shutdown")
        self.backend.disconnect()
        with self._lock:
            if self._fsm_state not in (RunnerState.ESTOP, RunnerState.FAULT):
                self._fsm_state = RunnerState.IDLE

    def _run_loop(self) -> None:
        try:
            self.backend.run_control_loop(self._on_step, self._stop_event)
        except Exception as exc:
            self._trigger_fault(f"control loop exception: {exc}")

    def _safe_zero_command(self) -> ControlCommand:
        """Build a NaN-safe zero-torque command without invoking dynamics/preview."""
        ndof = self.spec.ndof
        zeros_n = np.zeros(ndof, dtype=np.float64)
        zeros_3 = np.zeros(3, dtype=np.float64)
        diag = ControllerDiagnostics(
            q_ref=zeros_n.copy(),
            ee_pos=zeros_3.copy(),
            ee_des=zeros_3.copy(),
            ee_pos_err_m=0.0,
            ee_ori_err_rad=0.0,
            min_h=0.0,
            barrier=zeros_n.copy(),
            max_abs_r=0.0,
            nn_weight_norm=0.0,
            max_ddq_diff=0.0,
            max_torque_slack=0.0,
            qp_time_us=0.0,
            ctrl_time_us=0.0,
            max_abs_tau=0.0,
            tcp_force_n=0.0,
            max_abs_ah=0.0,
            max_w_hat=0.0,
            max_abs_do=0.0,
            max_robust_margin=0.0,
            cbf_active_mask=[False] * ndof,
            cbf_active_count=0,
            qp_bypassed=True,
            qp_status="fault",
        )
        return ControlCommand(tau_total=zeros_n, qp_ok=False, diagnostics=diag)

    def _on_step(self, state: RobotState, dt: float) -> tuple[ControlCommand, bool]:
        with self._lock:
            if self._fsm_state in (RunnerState.ESTOP, RunnerState.FAULT):
                return self._safe_zero_command(), False

            try:
                self.watchdog.validate_state(state, check_timeout=True)
                if (
                    self._target_smoothing_tau_s > 0.0
                    and self._target_pos_goal is not None
                    and self._target_pos_filtered is not None
                    and dt > 0.0
                ):
                    alpha = 1.0 - math.exp(-dt / self._target_smoothing_tau_s)
                    self._target_pos_filtered = self._target_pos_filtered + alpha * (
                        self._target_pos_goal - self._target_pos_filtered
                    )
                    self.controller.set_target(self._target_pos_filtered, self._target_quat_goal)
                cmd = self.controller.step(state, dt)
                safe_tau = self.watchdog.filter_command(cmd, dt)
                cmd = ControlCommand(tau_total=safe_tau, qp_ok=cmd.qp_ok, diagnostics=cmd.diagnostics)
            except SafetyFault as fault:
                self._trigger_fault(str(fault))
                return self._safe_zero_command(), False

            drag = self.backend.get_drag_force_state()
            if self._logger is not None:
                self._logger.write(state=state, cmd=cmd, tau_applied=safe_tau, drag=drag)

            self._publish_snapshot(state, cmd, force=False)
            return cmd, True

    def _publish_snapshot(
        self,
        state: RobotState,
        cmd: ControlCommand,
        *,
        force: bool,
    ) -> None:
        now = time.monotonic()
        if not force and (now - self._last_telemetry_mono) < self._telemetry_period:
            return
        self._last_telemetry_mono = now
        diag = cmd.diagnostics
        drag = self.backend.get_drag_force_state()
        link_poses = self.dynamics.link_poses(state.q)
        rec = (
            {"active": True, "samples": self._logger.samples, "path": str(self._logger.csv_path)}
            if self._logger is not None
            else {"active": False, "samples": 0, "path": ""}
        )
        self._latest_frame = TelemetryFrame(
            t_s=float(state.t_s),
            state=self._fsm_state.value,
            robot=self.spec.name,
            variant=self.controller.variant,
            q=state.q.tolist(),
            dq=state.dq.tolist(),
            q_ref=diag.q_ref.tolist(),
            tau_cmd=cmd.tau_total.tolist(),
            tau_lim=self.spec.tau_lim.tolist(),
            link_poses=link_poses,
            ee_pos=diag.ee_pos.tolist(),
            ee_des=diag.ee_des.tolist(),
            ee_pos_err_m=float(diag.ee_pos_err_m),
            ee_ori_err_rad=float(diag.ee_ori_err_rad),
            wrench_tcp=state.wrench_tcp_base.tolist(),
            drag_force=drag.to_dict(),
            metrics=diag.to_metrics_dict(),
            recording=rec,
            fault_reason=self._fault_reason,
        )

    def _trigger_fault(self, reason: str, *, is_estop: bool = False) -> None:
        with self._lock:
            self._fault_reason = reason
            self._fsm_state = RunnerState.ESTOP if is_estop else RunnerState.FAULT
            self.watchdog.latch_estop(reason)
            if self._logger is not None:
                self._logger.record_failure(reason)
                self._stop_recording()
            self.backend.safe_stop(reason)
            if self._latest_frame is not None:
                prev = self._latest_frame
                self._latest_frame = TelemetryFrame(
                    t_s=prev.t_s,
                    state=self._fsm_state.value,
                    robot=prev.robot,
                    variant=prev.variant,
                    q=list(prev.q),
                    dq=list(prev.dq),
                    q_ref=list(prev.q_ref),
                    tau_cmd=[0.0] * self.spec.ndof,
                    tau_lim=list(prev.tau_lim),
                    link_poses=prev.link_poses,
                    ee_pos=list(prev.ee_pos),
                    ee_des=list(prev.ee_des),
                    ee_pos_err_m=prev.ee_pos_err_m,
                    ee_ori_err_rad=prev.ee_ori_err_rad,
                    wrench_tcp=list(prev.wrench_tcp),
                    drag_force=self.backend.get_drag_force_state().to_dict(),
                    metrics=dict(prev.metrics),
                    recording={"active": False, "samples": 0, "path": ""},
                    fault_reason=reason,
                )

    def _start_recording(self) -> dict[str, Any]:
        with self._lock:
            if self._logger is None:
                self._logger = ExperimentLogger(
                    self._recordings_dir,
                    robot_name=self.spec.name,
                    variant=self.controller.variant,
                    ndof=self.spec.ndof,
                )
            return {"active": True, "samples": self._logger.samples, "path": str(self._logger.csv_path)}

    def _stop_recording(self) -> dict[str, Any]:
        with self._lock:
            if self._logger is None:
                return {"active": False, "samples": 0, "path": ""}
            path = str(self._logger.close())
            samples = self._logger.samples
            self._logger = None
            return {"active": False, "samples": samples, "path": path}

    def handle_command(self, message: dict[str, Any]) -> dict[str, Any]:
        """Handle inbound dashboard WebSocket or REST control commands."""
        cmd_type = str(message.get("type", "")).strip().lower()
        payload = message.get("payload") if isinstance(message.get("payload"), dict) else message

        if cmd_type == "drag_force":
            active = bool(payload.get("active", False))
            self.backend.set_drag_force(
                active=active,
                link_name=str(payload.get("link_name", "")),
                hit_local=np.asarray(payload["hit_local"], dtype=np.float64)
                if "hit_local" in payload and payload["hit_local"] is not None
                else None,
                target_world=np.asarray(payload["target_world"], dtype=np.float64)
                if "target_world" in payload and payload["target_world"] is not None
                else None,
            )
            return {"ok": True, "type": cmd_type, "active": active}

        if cmd_type == "set_target":
            ee_pos = np.asarray(payload["ee_pos"], dtype=np.float64).reshape(3)
            ee_quat = (
                np.asarray(payload["ee_quat_xyzw"], dtype=np.float64).reshape(4)
                if payload.get("ee_quat_xyzw") is not None
                else None
            )
            with self._lock:
                if self._target_smoothing_tau_s <= 0.0:
                    self.controller.set_target(ee_pos, ee_quat)
                else:
                    if self._target_pos_filtered is None:
                        self._target_pos_filtered = (
                            np.asarray(self._latest_frame.ee_des, dtype=np.float64).reshape(3).copy()
                            if self._latest_frame is not None
                            else ee_pos.copy()
                        )
                    self._target_pos_goal = ee_pos.copy()
                    self._target_quat_goal = ee_quat.copy() if ee_quat is not None else None
            return {"ok": True, "type": cmd_type}

        if cmd_type == "set_variant":
            variant = str(payload["variant"])
            with self._lock:
                self.controller.set_variant(variant)
            return {"ok": True, "type": cmd_type, "variant": variant}

        if cmd_type == "pulse_test":
            target = str(payload.get("target", "tcp"))
            force_n = float(payload.get("force_n", 15.0))
            duration_s = float(payload.get("duration_s", 0.6))
            self.backend.trigger_pulse(target=target, force_n=force_n, duration_s=duration_s)
            return {"ok": True, "type": cmd_type, "target": target, "force_n": force_n}

        if cmd_type == "record":
            action = str(payload.get("action", "start")).lower()
            rec = self._start_recording() if action == "start" else self._stop_recording()
            return {"ok": True, "type": cmd_type, "recording": rec}

        if cmd_type == "estop":
            self._trigger_fault("Operator E-STOP", is_estop=True)
            return {"ok": True, "type": cmd_type, "state": RunnerState.ESTOP.value}

        if cmd_type == "clear_estop":
            if self.backend.mode != "sim":
                return {"ok": False, "error": "Hardware E-STOP requires physical restart"}
            self.watchdog.clear_estop()
            return self.handle_command({"type": "reset"})

        if cmd_type == "reset":
            if self.backend.mode != "sim":
                return {"ok": False, "error": "Reset is only available in simulation mode"}
            self._restart_sim(self.spec.name, self.controller.variant)
            return {"ok": True, "type": cmd_type, "state": self.fsm_state.value}

        if cmd_type == "set_robot":
            if self.backend.mode != "sim":
                return {"ok": False, "error": "Robot switching is disabled on real hardware"}
            new_robot = normalize_robot_name(str(payload["robot"]))
            self._restart_sim(new_robot, self.controller.variant)
            return {"ok": True, "type": cmd_type, "robot": new_robot, "info": self.get_info()}

        return {"ok": False, "error": f"Unknown command type '{cmd_type}'"}

    def _restart_sim(self, robot_name: str, variant: str) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._stop_recording()
        self.backend.disconnect()

        new_cfg = load_robot_config(robot_name)
        new_backend = NewtonBackend(
            new_cfg,
            device=getattr(self.backend, "device", "cpu"),
            substeps=getattr(self.backend, "substeps", 2),
            realtime_pacing=getattr(self.backend, "realtime_pacing", True),
            verify_parity=False,
        )
        with self._lock:
            self.backend = new_backend
            self.config = new_cfg
            self.spec = new_cfg.spec
            self.dynamics = PinocchioDynamicsModel(self.spec)
            self.controller = self._controller_factory(self.config, self.dynamics, variant)
            self.watchdog = SafetyWatchdog(self.spec, WatchdogConfig.from_control_dict(self.config.control))
            self._target_smoothing_tau_s = max(
                0.0, float(self.config.control.get("target_smoothing_tau_s", 0.05))
            )
            self._target_pos_goal = None
            self._target_pos_filtered = None
            self._target_quat_goal = None
        self.start()
