"""Newton 1.9.0 physics backend with native joint armature, realistic plant fidelity, and link drag."""

from __future__ import annotations

import threading
import time

import newton
import numpy as np
import warp as wp

from scic.dynamics.pinocchio_model import PinocchioDynamicsModel
from scic.hal.base import RobotBackend, StepCallback
from scic.types import (
    ControlCommand,
    DragForceState,
    PlantFidelityConfig,
    RobotConfig,
    RobotState,
)

DRAG_STIFFNESS_N_M = 300.0
DRAG_DAMPING_NS_M = 12.0
DRAG_FORCE_MAX_N = 30.0


def _quat_rot(q_xyzw: np.ndarray, v: np.ndarray) -> np.ndarray:
    x, y, z, w = [float(c) for c in q_xyzw]
    qv = np.array([x, y, z], dtype=np.float64)
    t = 2.0 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


class TorqueActuator:
    """First-order torque servo lag + smooth Coulomb friction (plant-only)."""

    def __init__(self, fidelity: PlantFidelityConfig) -> None:
        self.fidelity = fidelity
        self._ndof = fidelity.reflected_armature.shape[0]
        self._motor_torque = np.zeros(self._ndof, dtype=np.float64)

    def reset(self, tau_init: np.ndarray | None = None) -> None:
        if tau_init is None:
            self._motor_torque.fill(0.0)
        else:
            self._motor_torque = np.asarray(tau_init, dtype=np.float64).copy()

    def apply(self, command: np.ndarray, dq: np.ndarray, dt: float) -> np.ndarray:
        cmd = np.asarray(command, dtype=np.float64)
        vel = np.asarray(dq, dtype=np.float64)
        if not self.fidelity.enabled:
            return cmd.copy()
        tau_c = self.fidelity.actuator_time_constant_s
        if tau_c > 0.0 and dt > 0.0:
            alpha = -np.expm1(-dt / tau_c)
            self._motor_torque += alpha * (cmd - self._motor_torque)
        else:
            self._motor_torque = cmd.copy()
        coulomb = self.fidelity.coulomb_friction * np.tanh(vel / self.fidelity.stiction_velocity)
        viscous = self.fidelity.viscous_damping * vel
        return self._motor_torque - coulomb - viscous


class NewtonBackend(RobotBackend):
    """Newton 1.9.0 Featherstone articulated plant backend for Kinova Gen3 and Franka Panda."""

    def __init__(
        self,
        config: RobotConfig,
        *,
        device: str = "cpu",
        substeps: int = 2,
        realtime_pacing: bool = True,
        verify_parity: bool = True,
        compute_only: bool = False,
    ) -> None:
        super().__init__(config, compute_only=compute_only)
        self.device = device
        self.substeps = max(1, int(substeps))
        self.realtime_pacing = bool(realtime_pacing)
        self.verify_parity = bool(verify_parity)
        self._loop_hz = float(config.control.get("loop_hz", 1000.0))
        self._dt = 1.0 / self._loop_hz

        self._model: newton.Model | None = None
        self._solver: newton.solvers.SolverFeatherstone | None = None
        self._state_in: newton.State | None = None
        self._state_out: newton.State | None = None
        self._control: newton.Control | None = None
        self._actuator = TorqueActuator(config.plant_fidelity)

        self._body_name_to_idx: dict[str, int] = {}
        self._body_com_local: np.ndarray = np.zeros((0, 3), dtype=np.float64)
        self._tcp_body_idx: int = 0
        self._body_push_idx: int = 0
        self._sim_time_s: float = 0.0
        self._last_tau_applied: np.ndarray = np.zeros(self.spec.ndof, dtype=np.float64)

        self._lock = threading.Lock()
        self._drag_active: bool = False
        self._drag_link_name: str = ""
        self._drag_hit_local: np.ndarray = np.zeros(3, dtype=np.float64)
        self._drag_target_world: np.ndarray = np.zeros(3, dtype=np.float64)
        self._drag_state = DragForceState()

        self._pulse_active: bool = False
        self._pulse_target: str = "tcp"
        self._pulse_force_vec: np.ndarray = np.zeros(3, dtype=np.float64)
        self._pulse_end_time_s: float = 0.0

        self._current_wrench_tcp = np.zeros(6, dtype=np.float64)
        self._paused = False
        self._noise_rng = np.random.default_rng(int(config.plant_fidelity.param_mismatch_seed) + 7919)

    @property
    def mode(self) -> str:
        return "sim"

    def connect(self) -> None:
        wp.init()
        if self.verify_parity:
            pin_model = PinocchioDynamicsModel(self.spec)
            pin_model.verify_newton_parity()

        builder = newton.ModelBuilder()
        builder.add_urdf(str(self.spec.urdf_path), floating=False)
        model = builder.finalize(device=self.device)
        if model.joint_dof_count != self.spec.ndof:
            raise RuntimeError(
                f"Newton model ndof={model.joint_dof_count} != spec.ndof={self.spec.ndof}"
            )

        # Pure raw torque mode: zero any implicit position/velocity servo gains
        model.joint_target_ke.assign(np.zeros(self.spec.ndof, dtype=np.float32))
        model.joint_target_kd.assign(np.zeros(self.spec.ndof, dtype=np.float32))

        # Apply plant-only fidelity: native reflected harmonic-drive rotor inertia & parametric mismatch
        pf = self.config.plant_fidelity
        if pf.enabled:
            model.joint_armature.assign(pf.reflected_armature.astype(np.float32))
            if abs(pf.param_mismatch_scale) > 1.0e-9:
                masses_0 = model.body_mass.numpy().astype(np.float64)
                inertias_0 = model.body_inertia.numpy().astype(np.float64)
                com_0 = model.body_com.numpy().astype(np.float64)
                if pf.param_mismatch_mode == "per_link_random":
                    rng = np.random.default_rng(int(pf.param_mismatch_seed))
                    dp = abs(float(pf.param_mismatch_scale))
                    m_scales = np.clip(1.0 + rng.uniform(-dp, dp, size=masses_0.shape), 0.25, 2.5)
                    i_scales = np.clip(1.0 + rng.uniform(-dp, dp, size=(masses_0.shape[0], 1, 1)), 0.25, 2.5)
                    com_shift = rng.uniform(-0.02 * dp, 0.02 * dp, size=com_0.shape)
                    # Keep world/base static body untouched
                    m_scales[0] = 1.0
                    i_scales[0] = 1.0
                    com_shift[0] = 0.0
                    masses = masses_0 * m_scales
                    inertias = inertias_0 * i_scales
                    inv_inertias = model.body_inv_inertia.numpy().astype(np.float64) / i_scales
                    model.body_com.assign((com_0 + com_shift).astype(np.float32))
                else:
                    scale = float(1.0 + pf.param_mismatch_scale)
                    masses = masses_0 * scale
                    inertias = inertias_0 * scale
                    inv_inertias = model.body_inv_inertia.numpy().astype(np.float64) / scale
                inv_masses = np.zeros_like(masses)
                np.divide(1.0, masses, out=inv_masses, where=masses > 0.0)
                model.body_mass.assign(masses.astype(np.float32))
                model.body_inv_mass.assign(inv_masses.astype(np.float32))
                model.body_inertia.assign(inertias.astype(np.float32))
                model.body_inv_inertia.assign(inv_inertias.astype(np.float32))

        self._model = model
        self._solver = newton.solvers.SolverFeatherstone(
            model, angular_damping=0.0, update_mass_matrix_interval=1
        )
        self._state_in = model.state()
        self._state_out = model.state()
        self._control = model.control()
        self._body_com_local = model.body_com.numpy().astype(np.float64)

        self._body_name_to_idx.clear()
        for idx, lbl in enumerate(model.body_label):
            leaf = lbl.rsplit("/", 1)[-1]
            self._body_name_to_idx[leaf] = idx

        self._tcp_body_idx = self._body_name_to_idx.get(
            self.spec.tcp_link, self._body_name_to_idx.get(self.spec.ee_link, model.body_count - 1)
        )
        # Default mid-arm link for deterministic unmeasured body push tests
        mid_candidates = ("forearm_link", "panda_link4", "half_arm_2_link", "panda_link3")
        self._body_push_idx = next(
            (self._body_name_to_idx[c] for c in mid_candidates if c in self._body_name_to_idx),
            max(1, model.body_count // 2),
        )
        self.reset(self.spec.q_home)

    def reset(self, q: np.ndarray | None = None) -> RobotState:
        if self._model is None or self._state_in is None:
            raise RuntimeError("NewtonBackend.connect() must be called before reset()")
        q0 = self.spec.q_home if q is None else np.asarray(q, dtype=np.float64)
        self._state_in.joint_q.assign(q0.astype(np.float32))
        self._state_in.joint_qd.assign(np.zeros(self.spec.ndof, dtype=np.float32))
        self._state_in.clear_forces()
        newton.eval_fk(self._model, self._state_in.joint_q, self._state_in.joint_qd, self._state_in)
        self._actuator.reset()
        self._sim_time_s = 0.0
        self._last_tau_applied.fill(0.0)
        self._current_wrench_tcp.fill(0.0)
        with self._lock:
            self._drag_active = False
            self._pulse_active = False
            self._drag_state = DragForceState()
            self._paused = False
        return self.read_state()

    def prepare(self) -> RobotState:
        return self.read_state()

    def activate(self, seed_torque: np.ndarray) -> RobotState:
        self._actuator.reset(seed_torque)
        self._paused = False
        return self.read_state()

    def read_state(self) -> RobotState:
        if self._state_in is None:
            raise RuntimeError("NewtonBackend not connected")
        q = self._state_in.joint_q.numpy().astype(np.float64)
        dq = self._state_in.joint_qd.numpy().astype(np.float64)
        if self.config.plant_fidelity.enabled and self.config.plant_fidelity.velocity_noise_std > 0.0:
            dq = dq + self._noise_rng.normal(0.0, self.config.plant_fidelity.velocity_noise_std, size=dq.shape)
        return RobotState(
            t_s=self._sim_time_s,
            q=q,
            dq=dq,
            tau_measured=self._last_tau_applied.copy(),
            wrench_tcp_base=self._current_wrench_tcp.copy(),
            wrench_valid=True,
            state_age_s=0.0,
            wrench_age_s=0.0,
        )

    def _compute_external_forces(self) -> tuple[np.ndarray | None, np.ndarray, DragForceState]:
        """Compute per-body world COM spatial wrench (body_f), measured TCP wrench, and UI state."""
        assert self._model is not None and self._state_in is not None
        with self._lock:
            drag_active = self._drag_active
            drag_link = self._drag_link_name
            hit_local = self._drag_hit_local.copy()
            target_world = self._drag_target_world.copy()
            pulse_active = self._pulse_active
            pulse_target = self._pulse_target
            pulse_vec = self._pulse_force_vec.copy()
            pulse_end = self._pulse_end_time_s

        if pulse_active and self._sim_time_s > pulse_end:
            with self._lock:
                self._pulse_active = False
            pulse_active = False

        if not drag_active and not pulse_active:
            return None, np.zeros(6, dtype=np.float64), DragForceState()

        body_q = self._state_in.body_q.numpy().astype(np.float64)
        body_qd = self._state_in.body_qd.numpy().astype(np.float64)
        body_f = np.zeros((self._model.body_count, 6), dtype=np.float32)
        measured_tcp_wrench = np.zeros(6, dtype=np.float64)
        vis_state = DragForceState()

        if drag_active and drag_link in self._body_name_to_idx:
            b_idx = self._body_name_to_idx[drag_link]
            bq = body_q[b_idx]
            bqd = body_qd[b_idx]
            p_origin = bq[:3]
            quat = bq[3:7]
            p_com = p_origin + _quat_rot(quat, self._body_com_local[b_idx])
            p_hit = p_origin + _quat_rot(quat, hit_local)
            r_com_to_hit = p_hit - p_com
            v_hit = bqd[:3] + np.cross(bqd[3:6], r_com_to_hit)

            f_raw = DRAG_STIFFNESS_N_M * (target_world - p_hit) - DRAG_DAMPING_NS_M * v_hit
            mag = float(np.linalg.norm(f_raw))
            if mag > DRAG_FORCE_MAX_N:
                f_raw = f_raw * (DRAG_FORCE_MAX_N / mag)
                mag = DRAG_FORCE_MAX_N

            # Inject world force + moment about body COM into Newton state.body_f
            moment_com = np.cross(r_com_to_hit, f_raw)
            body_f[b_idx, :3] += f_raw.astype(np.float32)
            body_f[b_idx, 3:6] += moment_com.astype(np.float32)

            # Link-role split: TCP/bracelet/hand enters measured wrench; upstream links are unmeasured disturbances
            is_tcp = drag_link in (
                self.spec.ee_link,
                self.spec.tcp_link,
                "panda_link8",
                "panda_leftfinger",
                "panda_rightfinger",
            )
            role = "tcp" if is_tcp else "body"
            if is_tcp:
                ee_idx = self._body_name_to_idx.get(self.spec.ee_link, self._tcp_body_idx)
                p_tcp = body_q[ee_idx, :3]
                measured_tcp_wrench[:3] += f_raw
                measured_tcp_wrench[3:6] += np.cross(p_hit - p_tcp, f_raw)

            vis_state = DragForceState(
                active=True,
                link_name=drag_link,
                role=role,
                origin_world=p_hit,
                force_world=f_raw,
                mag_n=mag,
            )

        if pulse_active:
            is_tcp_pulse = pulse_target == "tcp"
            b_idx = self._tcp_body_idx if is_tcp_pulse else self._body_push_idx
            bq = body_q[b_idx]
            p_com = bq[:3] + _quat_rot(bq[3:7], self._body_com_local[b_idx])
            body_f[b_idx, :3] += pulse_vec.astype(np.float32)
            if is_tcp_pulse:
                measured_tcp_wrench[:3] += pulse_vec
            if not vis_state.active:
                lbl = self._model.body_label[b_idx].rsplit("/", 1)[-1]
                vis_state = DragForceState(
                    active=True,
                    link_name=lbl,
                    role="tcp" if is_tcp_pulse else "body",
                    origin_world=p_com,
                    force_world=pulse_vec.copy(),
                    mag_n=float(np.linalg.norm(pulse_vec)),
                )

        return body_f, measured_tcp_wrench, vis_state

    def send_torque(self, cmd: ControlCommand, state: RobotState, dt: float) -> np.ndarray:
        if self._model is None or self._solver is None or self._state_in is None or self._state_out is None or self._control is None:
            raise RuntimeError("NewtonBackend not connected")
        if self._paused:
            return np.zeros(self.spec.ndof, dtype=np.float64)

        tau_applied = self._actuator.apply(cmd.tau_total, state.dq, dt)
        body_f, tcp_wrench, drag_vis = self._compute_external_forces()
        self._current_wrench_tcp = tcp_wrench
        with self._lock:
            self._drag_state = drag_vis

        sub_dt = dt / self.substeps
        tau_f32 = tau_applied.astype(np.float32)
        for _ in range(self.substeps):
            self._control.clear()
            self._control.joint_f.assign(tau_f32)
            if body_f is None:
                self._state_in.clear_forces()
            else:
                self._state_in.body_f.assign(body_f)
            self._solver.step(self._state_in, self._state_out, self._control, None, sub_dt)
            self._state_in, self._state_out = self._state_out, self._state_in

        self._sim_time_s += dt
        self._last_tau_applied = tau_applied
        return tau_applied

    def safe_stop(self, reason: str) -> None:
        with self._lock:
            self._paused = True
            self._drag_active = False
            self._pulse_active = False
            self._drag_state = DragForceState()
        if self._state_in is not None:
            self._state_in.clear_forces()

    def run_control_loop(
        self,
        step_fn: StepCallback,
        stop_event: threading.Event,
    ) -> None:
        next_tick = time.perf_counter()
        while not stop_event.is_set():
            if self._paused:
                time.sleep(0.01)
                next_tick = time.perf_counter()
                continue

            state = self.read_state()
            cmd, keep_running = step_fn(state, self._dt)
            if not keep_running:
                break
            self.send_torque(cmd, state, self._dt)

            if self.realtime_pacing:
                next_tick += self._dt
                now = time.perf_counter()
                sleep_s = next_tick - now
                if sleep_s > 0.0005:
                    time.sleep(sleep_s)
                elif sleep_s < -0.05:
                    next_tick = now

    def set_drag_force(
        self,
        *,
        active: bool,
        link_name: str = "",
        hit_local: np.ndarray | None = None,
        target_world: np.ndarray | None = None,
    ) -> None:
        with self._lock:
            self._drag_active = bool(active)
            if active:
                self._drag_link_name = str(link_name)
                if hit_local is not None:
                    self._drag_hit_local = np.asarray(hit_local, dtype=np.float64).reshape(3)
                if target_world is not None:
                    self._drag_target_world = np.asarray(target_world, dtype=np.float64).reshape(3)
            else:
                self._drag_state = DragForceState()

    def trigger_pulse(
        self,
        *,
        target: str = "tcp",
        force_n: float = 15.0,
        duration_s: float = 0.6,
        direction: np.ndarray | None = None,
    ) -> None:
        dir_vec = (
            np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if direction is None
            else np.asarray(direction, dtype=np.float64).reshape(3)
        )
        norm = float(np.linalg.norm(dir_vec))
        if norm < 1.0e-9:
            dir_vec = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            dir_vec = dir_vec / norm
        clamped_n = float(np.clip(force_n, -DRAG_FORCE_MAX_N, DRAG_FORCE_MAX_N))
        with self._lock:
            self._pulse_active = True
            self._pulse_target = "tcp" if target == "tcp" else "body"
            self._pulse_force_vec = dir_vec * clamped_n
            self._pulse_end_time_s = self._sim_time_s + max(0.05, float(duration_s))

    def get_drag_force_state(self) -> DragForceState:
        with self._lock:
            return DragForceState(
                active=self._drag_state.active,
                link_name=self._drag_state.link_name,
                role=self._drag_state.role,
                origin_world=self._drag_state.origin_world.copy(),
                force_world=self._drag_state.force_world.copy(),
                mag_n=self._drag_state.mag_n,
            )
