"""Kinova Gen3 7-DoF hardware backends (ROS 2 hy_devices bridge & optional direct Kortex UDP)."""

from __future__ import annotations

import math
import threading
import time
from typing import Any

import numpy as np

from scic.control.wrench_processor import WrenchConfig, WrenchProcessor
from scic.dynamics.pinocchio_model import PinocchioDynamicsModel
from scic.hal.base import RobotBackend, StepCallback
from scic.types import ControlCommand, RobotConfig, RobotState


class KinovaRos2Backend(RobotBackend):
    """Fresh-sample-gated 1 kHz Kinova Gen3 backend talking to hy_devices/kinova_follower.

    Matches safety_critical_impedance_node.cpp semantics:
    - Subscribes to /kinova_f/pub/joint_states & /force_sensor/pub/raw_data
    - Integrates controller once per fresh joint sample (dt clamped to max_dt_s),
      repeating the last validated torque on intervening timer ticks
    - Isolates torque topic when compute_only=True
    - safe_stop() halts torque publication immediately and issues one bounded
      SwitchControlMode("cartesian") request (never zero-torque drop)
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
        self.robot_ip = robot_ip or str(hw.get("ip_address", "192.168.3.16"))
        self.use_measured_wrench = (
            bool(config.control.get("use_measured_wrench", False))
            if use_measured_wrench is None
            else bool(use_measured_wrench)
        )
        self._loop_hz = float(config.control.get("loop_hz", 1000.0))
        self._max_dt_s = float(config.control.get("max_dt_s", 0.01))
        self._state_timeout_s = float(config.control.get("state_timeout_s", 1.0))
        self._wrench_timeout_s = float(config.control.get("wrench_timeout_s", 0.1))
        self._require_fresh_wrench = bool(config.control.get("require_fresh_wrench", True))
        self._switch_timeout_s = float(hw.get("cartesian_switch_timeout_s", 5.0))
        self._topics = dict(hw.get("topics", {}))
        self._services = dict(hw.get("services", {}))

        self.wrench_processor = WrenchProcessor(
            WrenchConfig.from_dicts(hw.get("wrench", {}), config.control)
        )
        self._dynamics = PinocchioDynamicsModel(self.spec)

        self._lock = threading.Lock()
        self._q = self.spec.q_home.copy()
        self._dq = np.zeros(self.spec.ndof, dtype=np.float64)
        self._tau_meas = np.zeros(self.spec.ndof, dtype=np.float64)
        self._raw_wrench = np.zeros(6, dtype=np.float64)
        self._last_state_mono: float = 0.0
        self._last_wrench_mono: float = 0.0
        self._sample_seq: int = 0
        self._last_processed_seq: int = 0
        self._last_step_mono: float = 0.0
        self._last_tau_sent = np.zeros(self.spec.ndof, dtype=np.float64)
        self._torque_enabled = False
        self._fault_switch_sent = False

        self._rclpy: Any = None
        self._node: Any = None
        self._joint_state_msg_cls: Any = None
        self._torque_pub: Any = None
        self._switch_cli: Any = None
        self._spin_thread: threading.Thread | None = None
        self._spin_stop = threading.Event()

    @property
    def mode(self) -> str:
        return "kinova"

    def connect(self) -> None:
        try:
            import rclpy
            from geometry_msgs.msg import WrenchStamped
            from sensor_msgs.msg import JointState
        except ImportError as exc:
            raise RuntimeError(
                "ROS 2 rclpy environment not sourced. Source /opt/ros/jazzy/setup.bash "
                "and kinova_ws/install/setup.bash (or run inside docker/Dockerfile.kinova)."
            ) from exc

        self._rclpy = rclpy
        self._joint_state_msg_cls = JointState
        if not rclpy.ok():
            rclpy.init()
        self._node = rclpy.create_node("scic_kinova_backend")

        cmd_topic = (
            self._topics.get("compute_only_torque_command", "/kinova_f/test/safety_torque_command")
            if self.compute_only
            else self._topics.get("joint_torque_command", "/kinova_f/sub/joint_torque_command")
        )
        js_topic = self._topics.get("joint_states", "/kinova_f/pub/joint_states")
        wrench_topic = self._topics.get("measured_wrench", "/force_sensor/pub/raw_data")

        # Matches hy_devices/kinova_follower.cpp: sensor_msgs/msg/JointState with effort[]
        self._torque_pub = self._node.create_publisher(JointState, cmd_topic, 10)
        self._node.create_subscription(JointState, js_topic, self._on_joint_state, 10)
        if self.use_measured_wrench:
            self._node.create_subscription(WrenchStamped, wrench_topic, self._on_wrench, 10)

        try:
            from hy_devices.srv import SwitchControlMode

            srv_name = self._services.get("switch_control_mode", "/kinova_f/switch_control_mode")
            self._switch_cli = self._node.create_client(SwitchControlMode, srv_name)
            self._switch_srv_type = SwitchControlMode
        except ImportError:
            self._switch_cli = None
            self._switch_srv_type = None

        self._spin_stop.clear()
        self._spin_thread = threading.Thread(target=self._spin_loop, daemon=True)
        self._spin_thread.start()

    def _spin_loop(self) -> None:
        while not self._spin_stop.is_set() and self._rclpy.ok():
            self._rclpy.spin_once(self._node, timeout_sec=0.002)

    def _on_joint_state(self, msg: Any) -> None:
        name_to_idx = {n: i for i, n in enumerate(msg.name)}
        if not all(jn in name_to_idx for jn in self.spec.joint_names):
            return
        q = np.array([msg.position[name_to_idx[jn]] for jn in self.spec.joint_names], dtype=np.float64)
        dq = (
            np.array([msg.velocity[name_to_idx[jn]] for jn in self.spec.joint_names], dtype=np.float64)
            if len(msg.velocity) >= len(msg.name)
            else np.zeros(self.spec.ndof, dtype=np.float64)
        )
        eff = (
            np.array([msg.effort[name_to_idx[jn]] for jn in self.spec.joint_names], dtype=np.float64)
            if len(msg.effort) >= len(msg.name)
            else np.zeros(self.spec.ndof, dtype=np.float64)
        )
        now = time.monotonic()
        with self._lock:
            self._q = q
            self._dq = dq
            self._tau_meas = eff
            self._last_state_mono = now
            self._sample_seq += 1

    def _on_wrench(self, msg: Any) -> None:
        w = np.array(
            [
                msg.wrench.force.x,
                msg.wrench.force.y,
                msg.wrench.force.z,
                msg.wrench.torque.x,
                msg.wrench.torque.y,
                msg.wrench.torque.z,
            ],
            dtype=np.float64,
        )
        now = time.monotonic()
        with self._lock:
            self._raw_wrench = w
            self._last_wrench_mono = now

    def _call_switch_mode(self, target_mode: str) -> None:
        if self.compute_only or self._switch_cli is None or self._switch_srv_type is None:
            return
        if not self._switch_cli.wait_for_service(timeout_sec=self._switch_timeout_s):
            raise RuntimeError(f"SwitchControlMode service unavailable after {self._switch_timeout_s}s")
        req = self._switch_srv_type.Request()
        req.mode = target_mode
        fut = self._switch_cli.call_async(req)
        deadline = time.monotonic() + self._switch_timeout_s
        while not fut.done() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not fut.done():
            raise RuntimeError(f"SwitchControlMode('{target_mode}') timed out")
        resp = fut.result()
        if hasattr(resp, "success") and not resp.success:
            raise RuntimeError(f"SwitchControlMode('{target_mode}') rejected: {getattr(resp, 'message', '')}")

    def prepare(self) -> RobotState:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with self._lock:
                if self._sample_seq > 0:
                    break
            time.sleep(0.01)
        with self._lock:
            if self._sample_seq == 0:
                raise RuntimeError("No Kinova joint_states received during PREPARE")

        if self.use_measured_wrench and self.wrench_processor.cfg.auto_tare_on_prepare:
            self.wrench_processor.reset_tare()
            tare_deadline = time.monotonic() + 3.0
            while time.monotonic() < tare_deadline:
                with self._lock:
                    raw_w = self._raw_wrench.copy()
                    w_ts = self._last_wrench_mono
                if w_ts > 0.0 and self.wrench_processor.add_tare_sample(raw_w):
                    break
                time.sleep(0.005)
        return self.read_state()

    def activate(self, seed_torque: np.ndarray) -> RobotState:
        self._last_tau_sent = np.asarray(seed_torque, dtype=np.float64).copy()
        self._publish_torque(self._last_tau_sent)
        if not self.compute_only:
            self._call_switch_mode("joint_torque")
        self._torque_enabled = True
        self._last_step_mono = time.monotonic()
        return self.read_state()

    def read_state(self) -> RobotState:
        now = time.monotonic()
        with self._lock:
            q = self._q.copy()
            dq = self._dq.copy()
            tau_m = self._tau_meas.copy()
            raw_w = self._raw_wrench.copy()
            state_age = math.inf if self._last_state_mono == 0.0 else max(0.0, now - self._last_state_mono)
            wrench_age = math.inf if self._last_wrench_mono == 0.0 else max(0.0, now - self._last_wrench_mono)

        if self.use_measured_wrench:
            snap = self._dynamics.compute(q, dq)
            try:
                wrench_base, valid = self.wrench_processor.process(
                    raw_w,
                    snap.tcp_rot_base,
                    wrench_age_s=wrench_age,
                    use_measured_wrench=True,
                )
            except RuntimeError:
                wrench_base, valid = np.zeros(6, dtype=np.float64), False
        else:
            wrench_base, valid = np.zeros(6, dtype=np.float64), True

        return RobotState(
            t_s=now,
            q=q,
            dq=dq,
            tau_measured=tau_m,
            wrench_tcp_base=wrench_base,
            wrench_valid=valid,
            state_age_s=state_age,
            wrench_age_s=wrench_age if self.use_measured_wrench else 0.0,
        )

    def build_torque_message(self, tau: np.ndarray) -> Any:
        """Construct sensor_msgs/msg/JointState command matching kinova_follower.cpp."""
        msg_cls = self._joint_state_msg_cls
        if msg_cls is None:
            from sensor_msgs.msg import JointState as msg_cls
            self._joint_state_msg_cls = msg_cls

        msg = msg_cls()
        if self._node is not None and hasattr(self._node, "get_clock"):
            msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.name = list(self.spec.joint_names)
        msg.effort = [float(v) for v in tau]
        return msg

    def _publish_torque(self, tau: np.ndarray) -> None:
        if self._torque_pub is None:
            return
        self._torque_pub.publish(self.build_torque_message(tau))

    def send_torque(self, cmd: ControlCommand, state: RobotState, dt: float) -> np.ndarray:
        if not self._torque_enabled:
            return np.zeros(self.spec.ndof, dtype=np.float64)
        tau = np.asarray(cmd.tau_total, dtype=np.float64).copy()
        self._publish_torque(tau)
        self._last_tau_sent = tau
        return tau

    def safe_stop(self, reason: str) -> None:
        # Stop torque publication immediately; issue one bounded Cartesian fallback request
        self._torque_enabled = False
        if not self._fault_switch_sent and not self.compute_only:
            self._fault_switch_sent = True
            try:
                self._call_switch_mode("cartesian")
            except Exception:
                pass

    def run_control_loop(
        self,
        step_fn: StepCallback,
        stop_event: threading.Event,
    ) -> None:
        period = 1.0 / self._loop_hz
        while not stop_event.is_set():
            tick_start = time.monotonic()
            with self._lock:
                seq = self._sample_seq
                last_state_mono = self._last_state_mono
                last_wrench_mono = self._last_wrench_mono

            if seq != self._last_processed_seq:
                dt = min(self._max_dt_s, max(1.0e-4, tick_start - self._last_step_mono))
                self._last_processed_seq = seq
                self._last_step_mono = tick_start
                state = self.read_state()
                cmd, keep_running = step_fn(state, dt)
                if not keep_running:
                    break
                self.send_torque(cmd, state, dt)
            else:
                state_age = math.inf if last_state_mono == 0.0 else max(0.0, tick_start - last_state_mono)
                wrench_stale = (
                    self.use_measured_wrench
                    and self._require_fresh_wrench
                    and (last_wrench_mono == 0.0 or (tick_start - last_wrench_mono) > self._wrench_timeout_s)
                )
                if state_age > self._state_timeout_s or wrench_stale:
                    # Do NOT republish stale torque; hand stale state to watchdog -> safe_stop("cartesian")
                    self._torque_enabled = False
                    _, keep_running = step_fn(self.read_state(), period)
                    if keep_running:
                        self.safe_stop("Kinova feedback timeout")
                    break
                if self._torque_enabled:
                    # Repeat last validated torque on fresh intervening timer ticks (matches C++ node)
                    self._publish_torque(self._last_tau_sent)
            elapsed = time.monotonic() - tick_start
            if elapsed < period:
                time.sleep(period - elapsed)

    def disconnect(self) -> None:
        self._spin_stop.set()
        if self._spin_thread is not None:
            self._spin_thread.join(timeout=1.0)
        if self._node is not None:
            self._node.destroy_node()
            self._node = None


class KinovaDirectBackend(RobotBackend):
    """Optional standalone Kortex API (TCP 10000 / UDP 10001) 1 kHz cyclic torque backend.

    Requires the proprietary ``kortex_api`` Python wheel mounted into the environment.
    """

    def __init__(self, config: RobotConfig, *, robot_ip: str | None = None, compute_only: bool = False) -> None:
        super().__init__(config, compute_only=compute_only)
        self.robot_ip = robot_ip or str(config.hardware.get("ip_address", "192.168.3.16"))

    @property
    def mode(self) -> str:
        return "kinova"

    def connect(self) -> None:
        try:
            import kortex_api  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Direct Kortex backend requires the Kinova 'kortex_api' wheel. "
                "Use default ROS 2 transport (KinovaRos2Backend with hy_devices/kinova_follower) "
                "or mount the Kortex API wheel."
            ) from exc

    def prepare(self) -> RobotState:
        raise NotImplementedError("Mount kortex_api wheel to enable direct UDP cyclic control")

    def activate(self, seed_torque: np.ndarray) -> RobotState:
        raise NotImplementedError

    def read_state(self) -> RobotState:
        raise NotImplementedError

    def send_torque(self, cmd: ControlCommand, state: RobotState, dt: float) -> np.ndarray:
        raise NotImplementedError

    def safe_stop(self, reason: str) -> None:
        pass

    def run_control_loop(self, step_fn: StepCallback, stop_event: threading.Event) -> None:
        raise NotImplementedError
