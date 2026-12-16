"""Abstract RobotBackend interface shared across Newton simulation and real hardware."""

from __future__ import annotations

from abc import ABC, abstractmethod
import threading
from typing import Callable

import numpy as np

from scic.types import ControlCommand, DragForceState, RobotConfig, RobotSpec, RobotState

# Returns (ControlCommand, should_continue)
StepCallback = Callable[[RobotState, float], tuple[ControlCommand, bool]]


class RobotBackend(ABC):
    """Unified robot interface hiding physics simulation vs real hardware drivers."""

    def __init__(self, config: RobotConfig, *, compute_only: bool = False) -> None:
        self.config = config
        self.spec: RobotSpec = config.spec
        self.compute_only = bool(compute_only)

    @property
    @abstractmethod
    def mode(self) -> str:
        """Backend mode identifier: 'sim', 'kinova', or 'panda'."""

    @abstractmethod
    def connect(self) -> None:
        """Initialize simulator or establish connection to robot hardware."""

    @abstractmethod
    def prepare(self) -> RobotState:
        """Read initial state, run any sensor auto-tare, and ready hardware for engagement."""

    @abstractmethod
    def activate(self, seed_torque: np.ndarray) -> RobotState:
        """Transition robot to torque mode (or active sim) using validated seed torque."""

    @abstractmethod
    def read_state(self) -> RobotState:
        """Return latest joint/wrench state."""

    @abstractmethod
    def send_torque(self, cmd: ControlCommand, state: RobotState, dt: float) -> np.ndarray:
        """Apply validated total torque command; returns actual torque applied/sent."""

    @abstractmethod
    def safe_stop(self, reason: str) -> None:
        """Safely halt torque control per robot semantics (never drop an arm)."""

    @abstractmethod
    def run_control_loop(
        self,
        step_fn: StepCallback,
        stop_event: threading.Event,
    ) -> None:
        """Execute backend-native control cadence (sim fixed-dt, FCI callback, or ROS2 fresh-sample)."""

    def disconnect(self) -> None:
        """Release hardware/simulator resources."""

    def reset(self, q: np.ndarray | None = None) -> RobotState:
        """Reset simulation state (hardware backends simply return current state)."""
        return self.read_state()

    def set_drag_force(
        self,
        *,
        active: bool,
        link_name: str = "",
        hit_local: np.ndarray | None = None,
        target_world: np.ndarray | None = None,
    ) -> None:
        """Interactive 3D link force drag (simulation-only; no-op on hardware)."""

    def trigger_pulse(
        self,
        *,
        target: str = "tcp",
        force_n: float = 15.0,
        duration_s: float = 0.6,
        direction: np.ndarray | None = None,
    ) -> None:
        """Deterministic external force pulse test (simulation-only; no-op on hardware)."""

    def get_drag_force_state(self) -> DragForceState:
        """Current active external drag/pulse force visualization state."""
        return DragForceState()
